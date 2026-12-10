import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from harbor.agents.installed.hermes import Hermes
from harbor.environments.base import ExecResult
from harbor.models.agent.context import AgentContext
from harbor.models.task.config import TaskConfig
from harbor.trial.errors import AgentTimeoutError
from harbor.trial.scenario import ScenarioTrial
from harbor.utils.private_exec import private_exec


def test_interaction_config_roundtrip_and_static_step_rejection():
    config = TaskConfig.model_validate(
        {"interaction": {"driver": "example.driver:Driver"}}
    )
    assert TaskConfig.model_validate_toml(config.model_dump_toml()) == config
    with pytest.raises(ValueError, match="static steps"):
        TaskConfig.model_validate(
            {
                "interaction": {"driver": "example.driver:Driver"},
                "steps": [{"name": "step", "instruction": "do it"}],
            }
        )


def trial_for(driver):
    trial = object.__new__(ScenarioTrial)
    trial.interaction = driver
    trial._result = SimpleNamespace(agent_result=None, agent_execution=None)
    trial._agent_timeout_sec = 1
    trial._now = lambda: datetime.now(UTC)
    trial.task = SimpleNamespace(
        config=SimpleNamespace(agent=SimpleNamespace(user=None))
    )
    trial._sync_agent_output = AsyncMock()
    trial.config = SimpleNamespace(environment=SimpleNamespace(record=False))
    trial.agent_environment = SimpleNamespace()
    trial.paths = SimpleNamespace()
    return trial


@pytest.mark.asyncio
async def test_dynamic_inputs_use_run_then_resume_and_sum_usage():
    async def loop(execute):
        await execute("first", 0.5)
        await execute("second", 0.5)

    trial = trial_for(SimpleNamespace(run=loop))
    calls = []

    async def phase(**kwargs):
        calls.append((kwargs["instruction"], kwargs["resume"]))
        kwargs["target"].agent_result = AgentContext(
            n_input_tokens=10, n_output_tokens=2
        )

    trial._run_agent_phase = phase
    await trial._run_interaction()
    assert calls == [("first", False), ("second", True)]
    assert trial.result.agent_result.n_input_tokens == 20
    assert trial.result.agent_result.n_output_tokens == 4
    assert len(trial.result.agent_result.metadata["interaction_turns"]) == 2


@pytest.mark.asyncio
async def test_total_timeout_cancels_driver_and_waits_for_cleanup():
    cleaned = []

    async def loop(execute):
        try:
            await asyncio.sleep(10)
        finally:
            cleaned.append(True)

    trial = trial_for(SimpleNamespace(run=loop))
    trial._agent_timeout_sec = 0.01
    with pytest.raises(AgentTimeoutError):
        await trial._run_interaction()
    assert cleaned == [True]


@pytest.mark.asyncio
async def test_turn_timeout_preserves_its_deadline_instead_of_reporting_total_timeout():
    async def loop(execute):
        await execute("input", 0.5)

    trial = trial_for(SimpleNamespace(run=loop))
    trial._run_agent_phase = AsyncMock(
        side_effect=AgentTimeoutError("Agent execution timed out after 0.5 seconds")
    )
    with pytest.raises(AgentTimeoutError, match="after 0.5 seconds"):
        await trial._run_interaction()
    trial._sync_agent_output.assert_awaited_once()


@pytest.mark.asyncio
async def test_private_exec_never_places_secret_in_command_or_env(tmp_path):
    uploaded = []

    async def upload(source, destination):
        uploaded.append(json.loads(Path(source).read_text()))

    env = AsyncMock()
    env.upload_file.side_effect = upload
    env.exec.return_value = ExecResult(return_code=0)
    await private_exec(
        env, 'echo "$KEY"', {"KEY": "secret-value"}, pidfile="/tmp/process.json"
    )
    assert uploaded[0]["env"] == {"KEY": "secret-value"}
    assert "secret-value" not in repr(env.exec.call_args_list)
    assert len(env.exec.call_args_list) == 1


@pytest.mark.asyncio
async def test_hermes_native_oneshot_and_preinstalled(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    agent = Hermes(
        logs_dir=tmp_path,
        model_name="openai/test",
        preinstalled=True,
        oneshot=True,
        toolsets="n2a",
        config_overrides={"plugins": {"enabled": ["n2a"]}},
    )
    env = AsyncMock()
    env.exec.return_value = ExecResult(return_code=0, stdout="", stderr="")
    await agent.install(env)
    assert "curl" not in repr(env.exec.call_args_list)
    await agent.run("input", env, AgentContext())
    commands = [call.kwargs["command"] for call in env.exec.call_args_list]
    run = next(c for c in commands if "hermes --yolo -z" in c)
    assert "--usage-file" in run and "--toolsets n2a" in run
    assert "pipefail" in run


@pytest.mark.asyncio
async def test_oneshot_resumes_reported_session_and_counts_only_current_usage(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    agent = Hermes(logs_dir=tmp_path, model_name="openai/test", oneshot=True)
    commands = []
    reports = iter(
        [
            {
                "session_id": "native-123",
                "input_tokens": 12,
                "output_tokens": 3,
                "estimated_cost_usd": 1.0,
            },
            {
                "session_id": "native-123",
                "input_tokens": 20,
                "output_tokens": 5,
                "estimated_cost_usd": 1.5,
            },
            {
                "session_id": "native-456",
                "input_tokens": 7,
                "output_tokens": 1,
                "estimated_cost_usd": 0.2,
            },
        ]
    )

    async def execute(**kwargs):
        command = kwargs["command"]
        commands.append(command)
        if command == "cat /logs/agent/hermes-usage.json":
            return ExecResult(
                return_code=0,
                stdout=json.dumps(next(reports)),
            )
        return ExecResult(return_code=0, stdout="")

    environment = AsyncMock()
    environment.exec.side_effect = execute
    first, second, compacted = AgentContext(), AgentContext(), AgentContext()
    await agent.run("first", environment, first)
    await agent.resume("second", environment, second)
    assert agent._native_session_id == "native-123"
    assert any("--resume native-123" in command for command in commands)
    assert any("--session-id native-123" in command for command in commands)
    assert first.n_input_tokens == 12 and second.n_input_tokens == 8
    assert first.n_output_tokens == 3 and second.n_output_tokens == 2
    assert first.cost_usd == 1.0 and second.cost_usd == 0.5
    await agent.resume("third", environment, compacted)
    assert compacted.n_input_tokens == 7 and compacted.cost_usd == 0.2
    assert sum(c.endswith("rm -f /logs/agent/hermes-usage.json") for c in commands) == 3
