"""Scenario compatibility with upstream identity, grading and recording contracts."""

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from harbor.agents.installed.base import AgentAuthenticationError
from harbor.agents.installed.hermes import NativeTurnError
from harbor.agents.installed.persistent_acp import ACPResultError
from harbor.environments.factory import EnvironmentFactory
from harbor.models.agent.context import AgentContext, ModelUsage
from harbor.models.task.verifier_mode import VerifierEnvironmentMode
from harbor.models.trial.config import TrialConfig
from harbor.models.trial.error_policy import ErrorPolicyOverride
from harbor.models.trial.paths import TrialPaths
from harbor.trial import deadline
from harbor.trial.errors import AgentTimeoutError
from harbor.trial.hooks import TrialEvent
from harbor.trial.scenario import ScenarioTrial
from harbor.trial.trial import Trial
from harbor.viewer.server import create_app
from tests.unit.test_interaction import trial_for
from tests.unit.test_single_step_trial import _verifier_trial
from tests.unit.trial.test_deadline import FakeClock, POLL, SUSPEND
from tests.unit.trial.test_resolved_timeouts import _make_task
from tests.unit.trial.test_workspace_recording import frame


@pytest.mark.parametrize("kind", ["single", "multi", "scenario"])
@pytest.mark.parametrize("reserved", [False, True])
async def test_reserved_identity_reaches_constructor_result_and_hook(
    tmp_path, monkeypatch, kind, reserved
):
    toml = {
        "single": "",
        "multi": '[[steps]]\nname="first"\ninstruction="work"\n',
        "scenario": '[interaction]\ndriver="optional:Driver"\n',
    }[kind]
    task = _make_task(tmp_path, toml)
    if kind == "multi":
        step = task / "steps" / "first"
        (step / "tests").mkdir(parents=True)
        (step / "tests" / "test.sh").write_text("#!/bin/sh\nexit 0\n")
        (step / "instruction.md").write_text("work")
    monkeypatch.setattr(ScenarioTrial, "_configure_interaction", lambda self: None)
    selected = uuid4() if reserved else None
    trial = await Trial.create(
        TrialConfig(
            task={"path": task},
            agent={"name": "nop"},
            trial_name="identity",
            trials_dir=tmp_path / "jobs",
        ),
        trial_id=selected,
    )
    try:
        if selected is not None:
            assert trial.id == selected
        assert trial.id is not None
        trial._init_result()
        assert trial.result.id == trial.id
        hook = AsyncMock()
        trial.add_hook(TrialEvent.START, hook)
        await trial._emit(TrialEvent.START)
        assert hook.await_args.args[0].trial_id == trial.id
    finally:
        trial._close_logger_handler()


@pytest.mark.parametrize("mode", list(VerifierEnvironmentMode))
@pytest.mark.parametrize("override", [None, False, True])
@pytest.mark.parametrize(
    "error,grade,valid",
    [
        (AgentAuthenticationError("bad credentials"), False, False),
        (AgentTimeoutError("deadline"), True, True),
        (NativeTurnError("native failed", native_settled=True), True, False),
        (ACPResultError({"error": "provider failed"}), True, False),
    ],
)
async def test_scenario_policy_controls_grading_and_retains_cleanup(
    tmp_path, monkeypatch, mode, override, error, grade, valid
):
    source = _verifier_trial()
    trial = object.__new__(ScenarioTrial)
    trial.__dict__.update(source.__dict__)
    trial.logger = Mock()
    trial.config.override_error_policy = (
        {}
        if override is None
        else {type(error).__name__: ErrorPolicyOverride(should_grade=override)}
    )
    trial.paths.exception_message_path = tmp_path / "exception.txt"
    trial._run_interaction = AsyncMock(side_effect=error)
    trial._sync_agent_output = AsyncMock()
    trial._upload_agent_logs = AsyncMock()
    trial._collect_artifacts = AsyncMock()
    trial._stop_agent_environment = AsyncMock()
    monkeypatch.setattr(
        "harbor.trial.single_environment.resolve_task_verifier_mode",
        lambda config: mode,
    )
    await trial._run()
    assert trial.result.exception_info.policy.has_valid_reward is valid
    expected = grade if override is None else override
    assert (trial.result.verifier is not None) is expected
    trial._collect_artifacts.assert_awaited_once()
    trial._stop_agent_environment.assert_awaited_once()


async def test_scenario_total_deadline_counts_suspend_and_waits_for_cleanup(
    monkeypatch,
):
    cleaned = asyncio.Event()

    async def driver(execute):
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            cleaned.set()

    trial = trial_for(SimpleNamespace(run=driver))
    trial._agent_timeout_sec = 60
    monkeypatch.setattr(deadline, "sleep_aware_clock", lambda: FakeClock(SUSPEND))
    monkeypatch.setattr(deadline, "POLL_INTERVAL_SEC", POLL)
    with pytest.raises(AgentTimeoutError, match="Interaction task exceeded"):
        await asyncio.wait_for(trial._run_interaction(), 1)
    assert cleaned.is_set()
    assert trial.result.agent_execution.finished_at is not None


async def test_zero_total_deadline_does_not_admit_input():
    driver = AsyncMock()
    trial = trial_for(SimpleNamespace(run=driver))
    trial._agent_timeout_sec = 0
    with pytest.raises(AgentTimeoutError):
        await trial._run_interaction()
    driver.assert_not_awaited()


@pytest.mark.parametrize("failed", [False, True])
async def test_one_recording_preserves_two_turns_and_failure_for_viewer(
    tmp_path, monkeypatch, failed
):
    reader = asyncio.StreamReader()
    reader.feed_data(frame({"commit": "baseline", "root": "/app", "time": 1}))
    opens = []

    @asynccontextmanager
    async def process(command):
        opens.append(command)

        def close():
            reader.feed_data(frame({"commit": "end", "time": 4}))
            reader.feed_eof()

        yield Mock(stdout=reader, stdin=Mock(close=close))

    @asynccontextmanager
    async def connect(handle):
        yield Mock(process=process)

    monkeypatch.setattr(EnvironmentFactory, "connect_ssh", connect)

    async def driver(execute):
        await execute("first", 1)
        await execute("second", 1)

    trial = trial_for(SimpleNamespace(run=driver))
    trial.paths = TrialPaths(tmp_path / "job" / "trial")
    trial.config.environment.record = True
    trial.agent_environment = Mock(logger=Mock())

    async def phase(**kwargs):
        assert kwargs["record"] is False
        text = kwargs["instruction"]
        reader.feed_data(
            frame({"path": "file", "file": {"size": len(text), "text": text}})
        )
        reader.feed_data(
            frame({"commit": "update", "time": 2 if text == "first" else 3})
        )
        await asyncio.sleep(0)
        if text == "second" and failed:
            raise AgentAuthenticationError("second input failed")
        kwargs["target"].agent_result = AgentContext(
            n_input_tokens=1,
            model_usage={"model": ModelUsage(n_input_tokens=1, cost_usd=0.1)},
        )

    trial._run_agent_phase = phase
    if failed:
        with pytest.raises(AgentAuthenticationError):
            await trial._run_interaction()
    else:
        await trial._run_interaction()
    assert len(opens) == 1
    client = TestClient(create_app(tmp_path))
    root = "/api/jobs/job/trials/trial/files/workspace"
    response = client.get(root + "/history.jsonl")
    assert response.status_code == 200
    history = [json.loads(row) for row in response.content.splitlines()]
    assert [row["kind"] for row in history] == ["baseline", "update", "update", "end"]
    for row, text in zip(history[1:3], ["first", "second"]):
        digest = row["changes"]["file"]["digest"]
        assert client.get(root + "/contents/" + digest).text == text
    assert trial.result.agent_result.model_usage["model"].n_input_tokens == (
        1 if failed else 2
    )


async def test_scenario_total_cost_does_not_report_partial_sum_as_complete():
    async def driver(execute):
        await execute("priced", 1)
        await execute("unpriced", 1)

    trial = trial_for(SimpleNamespace(run=driver))

    async def phase(**kwargs):
        priced = kwargs["instruction"] == "priced"
        kwargs["target"].agent_result = AgentContext(
            n_input_tokens=2,
            cost_usd=0.1 if priced else None,
            model_usage={
                "model": ModelUsage(n_input_tokens=2, cost_usd=0.1 if priced else None)
            },
        )

    trial._run_agent_phase = phase
    await trial._run_interaction()
    assert trial.result.agent_result.cost_usd is None
    assert trial.result.agent_result.model_usage["model"].cost_usd is None


@pytest.mark.parametrize("mounted", [False, True])
@pytest.mark.parametrize("network", ["public", "allowlist"])
@pytest.mark.parametrize("failed", [False, True])
async def test_scenario_final_output_and_web_controls_work_without_live_stream(
    tmp_path, mounted, network, failed
):
    from harbor.models.task.config import TaskConfig
    from harbor.models.trial.paths import EnvironmentPaths
    from tests.unit.trial.test_web_tool_policy import _phase_trial

    task_config = TaskConfig.model_validate(
        {
            "agent": {
                "network_mode": network,
                "allowed_hosts": ["model.example"] if network == "allowlist" else [],
            }
        }
    )
    source = _phase_trial(tmp_path, simulated_user=False, task_config=task_config)
    trial = object.__new__(ScenarioTrial)
    trial.__dict__.update(source.__dict__)
    trial.config.environment.stream = False
    trial.config.override_error_policy = {}
    trial._result = SimpleNamespace(
        agent_result=None, agent_execution=None, exception_info=None
    )
    trial._agent_timeout_sec = 5
    trial._are_agent_logs_downloaded = False
    trial.agent_env_paths = EnvironmentPaths()
    trial.agent_environment.is_path_mounted.return_value = mounted
    trial.agent_environment.prepare_logs_for_host = AsyncMock()
    trial.agent_environment.download_dir = AsyncMock()
    observed = []

    async def run(**kwargs):
        observed.append(trial.agent.options.disable_web_search)
        context = kwargs["context"]
        context.n_input_tokens = 2
        context.model_usage = {}
        if len(observed) == 2 and failed:
            raise AgentAuthenticationError("second turn denied")

    trial.agent.run = AsyncMock(side_effect=run)
    trial.agent.resume = AsyncMock(side_effect=run)

    async def driver(execute):
        await execute("first", 1)
        await execute("second", 1)

    trial.interaction = SimpleNamespace(run=driver)
    await trial._run_agent()
    assert observed == [network == "allowlist"] * 2
    assert trial.result.agent_result.n_input_tokens == 4
    assert (trial.result.exception_info is not None) is failed
    if mounted:
        assert trial.agent_environment.prepare_logs_for_host.await_count == 2
        trial.agent_environment.download_dir.assert_not_awaited()
    else:
        assert trial.agent_environment.download_dir.await_count == 2
        trial.agent_environment.prepare_logs_for_host.assert_not_awaited()
