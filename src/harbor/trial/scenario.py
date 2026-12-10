"""Dynamically arriving task inputs, separate from static single/multi-step trials."""

import asyncio
from typing import override

from harbor.agents.installed.base import NonZeroAgentExitCodeError
from harbor.models.agent.context import AgentContext
from harbor.models.task.task import Task
from harbor.models.trial.config import TrialConfig
from harbor.models.trial.result import StepResult, TimingInfo
from harbor.tasks.client import TaskDownloadResult
from harbor.trial.errors import AgentTimeoutError
from harbor.trial.interaction import load_interaction_driver
from harbor.trial.single_environment import SingleEnvironmentTrial


class ScenarioTrial(SingleEnvironmentTrial):
    """A task driver admits turns into one resumable agent session."""

    def __init__(
        self,
        config: TrialConfig,
        *,
        _task: Task | None = None,
        _task_download_result: TaskDownloadResult,
    ):
        if _task is not None and (_task.has_steps or _task.config.interaction is None):
            raise ValueError(
                "ScenarioTrial requires [interaction] and no static steps."
            )
        super().__init__(
            config, _task=_task, _task_download_result=_task_download_result
        )
        try:
            self._configure_interaction()
        except BaseException:
            self._close_logger_handler()
            raise

    def _configure_interaction(self) -> None:
        if self.user_agent is not None or self._load_trajectory is not None:
            raise ValueError(
                "Interaction tasks cannot use simulated users or load trajectories"
            )
        if not self.agent.capabilities.resume:
            raise ValueError("Interaction tasks require an agent with resume support")
        cfg = self.task.config.interaction
        if cfg is None:
            raise ValueError("ScenarioTrial requires [interaction]")
        self.interaction = load_interaction_driver(cfg.driver)(
            self.agent, self.agent_environment, self.paths.agent_dir, cfg.options
        )
        self.interaction.configure()

    @override
    async def _run_agent(self) -> None:
        try:
            await self._run_interaction()
        except (AgentTimeoutError, NonZeroAgentExitCodeError) as exc:
            self._record_exception(exc)
        finally:
            await self._sync_agent_output(self.result)

    async def _run_interaction(self) -> None:
        turns: list[StepResult] = []
        self.result.agent_execution = TimingInfo(started_at=self._now())

        async def execute(instruction: str, timeout_sec: float) -> AgentContext:
            target = StepResult(step_name=f"turn-{len(turns) + 1}")
            resume = bool(turns)
            turns.append(target)
            try:
                await self._run_agent_phase(
                    target=target,
                    instruction=instruction,
                    timeout_sec=timeout_sec,
                    user=self.task.config.agent.user,
                    resume=resume,
                )
            finally:
                self._are_agent_logs_downloaded = False
                await self._sync_agent_output(target)
            return target.agent_result or AgentContext()

        try:
            async with asyncio.timeout(self._agent_timeout_sec):
                await self.interaction.run(execute)
        except AgentTimeoutError:
            raise
        except TimeoutError as exc:
            raise AgentTimeoutError(
                "Interaction task exceeded its execution timeout"
            ) from exc
        finally:
            self.result.agent_execution.finished_at = self._now()
            total = AgentContext(
                metadata={
                    "interaction_turns": [t.model_dump(mode="json") for t in turns]
                }
            )
            for field in (
                "n_input_tokens",
                "n_cache_tokens",
                "n_output_tokens",
                "cost_usd",
            ):
                values = [
                    getattr(t.agent_result, field)
                    for t in turns
                    if t.agent_result is not None
                    and getattr(t.agent_result, field) is not None
                ]
                if values:
                    setattr(total, field, sum(values))
            self.result.agent_result = total
