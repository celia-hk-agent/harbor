"""Resident accounting reads raw sessions rather than CLI resume deltas."""

from unittest.mock import AsyncMock, Mock

import pytest

from harbor.agents.installed.claude_code import ClaudeCode
from harbor.agents.installed.codex import Codex
from harbor.agents.installed.openclaw import OpenClaw
from harbor.agents.installed.persistent_acp import ACPResultError, PersistentACP
from harbor.models.agent.context import AgentContext
from harbor.models.trajectories import Agent, FinalMetrics, Metrics, Step, Trajectory


def trajectory(tokens, *, basis=None, cli_cost=None):
    return Trajectory(
        session_id="same",
        agent=Agent(name="native", version="test", model_name="model"),
        steps=[
            Step(
                step_id=i + 1,
                source="agent",
                message="done",
                metrics=Metrics(
                    prompt_tokens=n,
                    cached_tokens=2,
                    completion_tokens=1,
                    cost_usd=n / 100,
                ),
            )
            for i, n in enumerate(tokens)
        ],
        final_metrics=FinalMetrics(
            total_prompt_tokens=sum(tokens),
            total_cached_tokens=2 * len(tokens),
            total_completion_tokens=len(tokens),
            total_cost_usd=cli_cost if cli_cost is not None else sum(tokens) / 100,
            extra={"cost_source": basis, "cost_from_cli_result": cli_cost is not None},
        ),
    )


@pytest.mark.parametrize(
    "agent_type,model",
    [
        (Codex, "openai/model"),
        (ClaudeCode, "anthropic/model"),
        (OpenClaw, "openai/model"),
    ],
)
@pytest.mark.parametrize("failed", [False, True])
async def test_native_cumulative_collector_is_differenced_once_and_keeps_failed_usage(
    tmp_path, monkeypatch, agent_type, model, failed
):
    agent = agent_type(logs_dir=tmp_path, model_name=model)
    monkeypatch.setattr(
        agent,
        "convert_trajectory",
        Mock(side_effect=[trajectory([10]), trajectory([10, 15])]),
    )
    post_run = Mock(side_effect=AssertionError("CLI resume collector must not run"))
    monkeypatch.setattr(agent, "populate_context_post_run", post_run)
    session = PersistentACP(agent, AsyncMock())
    receipt = {"id": "turn", "sessionId": "same", "stopReason": "end_turn"}
    session.request = AsyncMock(
        side_effect=[
            receipt,
            ACPResultError({"error": "failed", "id": "turn2", "sessionId": "same"})
            if failed
            else receipt,
        ]
    )
    first, second = AgentContext(), AgentContext()
    await session.run("first", first)
    if failed:
        with pytest.raises(ACPResultError):
            await session.run("second", second)
    else:
        await session.run("second", second)
    assert (first.n_input_tokens, second.n_input_tokens) == (10, 15)
    assert (first.n_cache_tokens, second.n_cache_tokens) == (2, 2)
    assert first.cost_usd + second.cost_usd == pytest.approx(0.25)
    assert second.model_usage["model"].n_input_tokens == 15
    assert second.model_usage["model"].cost_usd == pytest.approx(0.15)
    post_run.assert_not_called()
    assert (tmp_path / "trajectory.json").exists()


async def test_cost_source_change_uses_turn_estimate_then_new_comparable_totals(
    tmp_path, monkeypatch
):
    agent = ClaudeCode(logs_dir=tmp_path, model_name="anthropic/model")
    monkeypatch.setattr(
        agent,
        "convert_trajectory",
        Mock(
            side_effect=[
                trajectory([10], basis="provider-A", cli_cost=100),
                trajectory([10, 15], basis="provider-B", cli_cost=400),
                trajectory([10, 15, 15], basis="provider-B", cli_cost=410),
            ]
        ),
    )
    session = PersistentACP(agent, AsyncMock())
    session.request = AsyncMock(
        return_value={"id": "turn", "sessionId": "same", "stopReason": "end_turn"}
    )
    turns = []
    for text in ["first", "second", "third"]:
        result = AgentContext()
        await session.run(text, result)
        turns.append(result)
    assert [turn.cost_usd for turn in turns] == pytest.approx([100, 0.15, 10])
    assert turns[1].metadata["cost_source"] == "provider-B"


async def test_no_new_model_usage_is_explicit_and_cannot_backfill_session_totals(
    tmp_path, monkeypatch
):
    agent = Codex(logs_dir=tmp_path, model_name="openai/model")
    monkeypatch.setattr(
        agent, "convert_trajectory", Mock(return_value=trajectory([10]))
    )
    session = PersistentACP(agent, AsyncMock())
    session.request = AsyncMock(
        return_value={"id": "turn", "sessionId": "same", "stopReason": "end_turn"}
    )
    await session.run("first", AgentContext())
    second = AgentContext()
    await session.run("second", second)
    assert second.n_input_tokens == 0
    assert second.model_usage is not None
    assert sum(usage.n_input_tokens for usage in second.model_usage.values()) == 0
