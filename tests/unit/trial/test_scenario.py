import asyncio
import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from harbor.models.agent.context import AgentContext
from harbor.models.task.config import TaskConfig
from harbor.models.trial.config import TrialConfig
from harbor.trial.interaction import load_interaction_driver
from harbor.trial.multi_step import MultiStepTrial
from harbor.trial.scenario import ScenarioTrial
from harbor.trial.single_step import SingleStepTrial
from harbor.trial.trial import Trial


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "task_config,expected",
    [
        ({}, SingleStepTrial),
        ({"steps": [{"name": "first", "instruction": "work"}]}, MultiStepTrial),
        ({"interaction": {"driver": "missing_plugin:Driver"}}, ScenarioTrial),
    ],
)
async def test_factory_selects_distinct_workload_types(
    tmp_path, monkeypatch, task_config, expected
):
    config = TrialConfig(task={"path": tmp_path})
    task = SimpleNamespace(
        name="task",
        config=TaskConfig.model_validate(task_config),
        has_steps=bool(task_config.get("steps")),
    )
    monkeypatch.setattr(Trial, "_resolve_agent_skills", lambda config: None)
    monkeypatch.setattr(Trial, "_load_task", AsyncMock(return_value=(task, None)))
    monkeypatch.setattr(expected, "__init__", lambda self, *args, **kwargs: None)
    monkeypatch.setattr(Trial, "_create_bridge", AsyncMock())
    assert type(await Trial.create(config)) is expected


def test_missing_driver_reports_optional_install_without_importing_task_code():
    with pytest.raises(ImportError, match="Install the task's driver package"):
        load_interaction_driver("missing_harbor_scenario_driver:Driver")


def test_driver_requires_public_interface(monkeypatch):
    module = SimpleNamespace(Driver=object)
    monkeypatch.setattr(importlib, "import_module", lambda name: module)
    # Patch where the loader looks up its imported helper.
    monkeypatch.setattr("harbor.trial.interaction.import_module", lambda name: module)
    with pytest.raises(TypeError, match="extend InteractionDriver"):
        load_interaction_driver("example:Driver")


@pytest.mark.asyncio
async def test_explicit_cancel_waits_for_driver_cleanup_and_keeps_completed_usage():
    from tests.unit.test_interaction import trial_for

    running, cleaned = asyncio.Event(), asyncio.Event()

    async def loop(execute):
        try:
            await execute("first", 1)
            running.set()
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            cleaned.set()

    trial = trial_for(SimpleNamespace(run=loop))

    async def phase(**kwargs):
        kwargs["target"].agent_result = AgentContext(
            n_input_tokens=8, n_output_tokens=2, cost_usd=0.1
        )

    trial._run_agent_phase = phase
    task = asyncio.create_task(trial._run_interaction())
    await running.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cleaned.is_set()
    assert trial.result.agent_result.n_input_tokens == 8
    assert trial.result.agent_result.cost_usd == 0.1
    assert trial.result.agent_execution.finished_at is not None


def test_ordinary_trial_modules_have_no_n2a_dependency():
    import subprocess
    import sys

    code = """
import importlib.abc, sys
class RejectN2A(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('n2a_', 'integrations')):
            raise RuntimeError('unexpected optional dependency: ' + fullname)
sys.meta_path.insert(0, RejectN2A())
from harbor.trial.single_step import SingleStepTrial
from harbor.trial.multi_step import MultiStepTrial
from harbor.trial.trial import Trial
assert 'harbor.trial.scenario' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)
