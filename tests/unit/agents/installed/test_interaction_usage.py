"""Resident accounting reads raw sessions rather than CLI resume deltas."""

from unittest.mock import AsyncMock, Mock

import pytest

from harbor.agents.installed.claude_code import ClaudeCode
from harbor.agents.installed.codex import Codex
from harbor.agents.installed.openclaw import OpenClaw
from harbor.agents.installed.persistent_acp import ACPResultError, PersistentACP
from harbor.models.agent.context import AgentContext
from tests.unit.agents.installed.test_persistent_acp import artifact_environment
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
    session = PersistentACP(agent, artifact_environment(tmp_path))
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
    session = PersistentACP(agent, artifact_environment(tmp_path))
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
    session = PersistentACP(agent, artifact_environment(tmp_path))
    session.request = AsyncMock(
        return_value={"id": "turn", "sessionId": "same", "stopReason": "end_turn"}
    )
    await session.run("first", AgentContext())
    second = AgentContext()
    await session.run("second", second)
    assert second.n_input_tokens == 0
    assert second.model_usage is not None
    assert sum(usage.n_input_tokens for usage in second.model_usage.values()) == 0


@pytest.mark.parametrize("failed", [False, True])
async def test_openclaw_native_jsonl_populates_scalar_and_model_turn_totals(
    tmp_path, failed
):
    import json

    (tmp_path / "sessions").mkdir()
    (tmp_path / "acp-session.json").write_text(json.dumps({"sessionId": "native"}))
    path = tmp_path / "sessions" / "openclaw.session.jsonl"
    rows = []

    def append_turn(text, inputs, cache, outputs):
        rows.extend(
            [
                {
                    "type": "message",
                    "message": {
                        "role": "user",
                        "content": [{"type": "text", "text": text}],
                    },
                },
                {
                    "type": "message",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "done"}],
                        "usage": {
                            "input": inputs,
                            "cacheRead": cache,
                            "output": outputs,
                        },
                    },
                },
            ]
        )
        path.write_text("\n".join(map(json.dumps, rows)) + "\n")

    agent = OpenClaw(logs_dir=tmp_path, model_name="openai/model")
    session = PersistentACP(agent, artifact_environment(tmp_path))
    receipt = {"id": "turn", "sessionId": "native", "stopReason": "end_turn"}
    session.request = AsyncMock(
        side_effect=[
            receipt,
            ACPResultError(
                {"id": "failed", "sessionId": "native", "error": "native failure"}
            )
            if failed
            else receipt,
        ]
    )
    append_turn("first", 10, 3, 2)
    first = AgentContext()
    await session.run("first", first)
    append_turn("second", 15, 2, 3)
    second = AgentContext()
    if failed:
        with pytest.raises(ACPResultError):
            await session.run("second", second)
    else:
        await session.run("second", second)
    assert [first.n_input_tokens, second.n_input_tokens] == [13, 17]
    assert [first.n_cache_tokens, second.n_cache_tokens] == [3, 2]
    assert [first.n_output_tokens, second.n_output_tokens] == [2, 3]
    assert second.model_usage["openai/model"].n_input_tokens == second.n_input_tokens
    assert second.cost_usd is None
