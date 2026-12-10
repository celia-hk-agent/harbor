from typing import override

from harbor.agents.installed.base import NonZeroAgentExitCodeError
from harbor.models.task.task import Task
from harbor.models.trial.config import TrialConfig
from harbor.tasks.client import TaskDownloadResult
from harbor.trial.errors import AgentTimeoutError
from harbor.trial.single_environment import SingleEnvironmentTrial


class SingleStepTrial(SingleEnvironmentTrial):
    """A trial with one instruction, one agent run, and one optional verifier."""

    def __init__(
        self,
        config: TrialConfig,
        *,
        _task: Task | None = None,
        _task_download_result: TaskDownloadResult,
    ):
        if _task is not None and (
            _task.has_steps or _task.config.interaction is not None
        ):
            raise ValueError(
                "SingleStepTrial requires a task without steps or interaction."
            )
        super().__init__(
            config, _task=_task, _task_download_result=_task_download_result
        )

    @override
    async def _run_agent(self) -> None:
        try:
            await self._run_agent_phase(
                target=self.result,
                instruction=self.task.instruction,
                timeout_sec=self._agent_timeout_sec,
                user=self.task.config.agent.user,
                load=self._load_trajectory is not None,
            )
        except (AgentTimeoutError, NonZeroAgentExitCodeError) as exc:
            self._record_exception(exc)
        finally:
            await self._sync_agent_output(self.result)
