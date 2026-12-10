"""Actual resident/finite wrappers retain known counters across a missing receipt."""

import json
from unittest.mock import AsyncMock

import pytest

from harbor.agents.installed.hermes import Hermes
from harbor.agents.installed.codex import Codex
from harbor.agents.installed.persistent_acp import PersistentACP
from harbor.environments.base import ExecResult
from harbor.models.agent.context import AgentContext
from tests.unit.agents.installed.test_persistent_acp import artifact_environment


@pytest.mark.parametrize("mode", ["acp", "hermes-resident", "hermes-oneshot"])
async def test_known_gap_recovery_never_recounts_first_turn(
    tmp_path, monkeypatch, mode
):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    reports = [
        {
            "session_id": "one",
            "input_tokens": 10,
            "output_tokens": 2,
            "estimated_cost_usd": 0.1,
        },
        {},
        {
            "session_id": "one",
            "input_tokens": 30,
            "output_tokens": 6,
            "estimated_cost_usd": 0.3,
        },
    ]
    env = artifact_environment(tmp_path)
    if mode == "acp":
        agent = Codex(logs_dir=tmp_path, model_name="openai/test")
        snapshots = iter(
            [
                AgentContext(
                    n_input_tokens=10, n_output_tokens=2, cost_usd=0.1, model_usage={}
                ),
                AgentContext(model_usage={}),
                AgentContext(
                    n_input_tokens=30, n_output_tokens=6, cost_usd=0.3, model_usage={}
                ),
            ]
        )
        monkeypatch.setattr(agent, "collect_interaction_usage", lambda: next(snapshots))
        session = PersistentACP(agent, env)
        session.session_id = "one"
        session.request = AsyncMock(
            return_value={"id": "input", "sessionId": "one", "stopReason": "end_turn"}
        )

        async def execute(text, context):
            await session.run(text, context)
    else:
        agent = Hermes(
            logs_dir=tmp_path,
            model_name="openai/test",
            persistent=mode == "hermes-resident",
            oneshot=mode == "hermes-oneshot",
        )
        if mode == "hermes-resident":
            agent._native_session_id = "one"
            agent._interaction_metadata = {"session_id": "one"}
            agent.interaction_request = AsyncMock(
                side_effect=[
                    {"id": str(i), "ok": True, "usage": usage}
                    for i, usage in enumerate(reports)
                ]
            )
        else:
            snapshots = iter(reports)

            async def exec(**kwargs):
                return ExecResult(
                    return_code=0,
                    stdout=json.dumps(next(snapshots))
                    if kwargs["command"] == "cat /logs/agent/hermes-usage.json"
                    else "",
                )

            env.exec.side_effect = exec

        async def execute(text, context):
            if text == "first":
                await agent.run(text, env, context)
            else:
                await agent.resume(text, env, context)

    results = []
    for text in ["first", "missing", "recovered"]:
        context = AgentContext()
        await execute(text, context)
        results.append(context)
    assert [row.n_input_tokens for row in results] == [10, None, 20]
    assert [row.n_output_tokens for row in results] == [2, None, 4]
    assert results[1].cost_usd is None and results[1].model_usage == {}
    assert results[2].cost_usd == pytest.approx(0.2)
    assert sum(row.n_input_tokens or 0 for row in results) == 30
    assert "n_input_tokens" in results[2].metadata["usage_spans_gap"]
