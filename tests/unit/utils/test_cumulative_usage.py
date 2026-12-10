"""Missing observations do not erase cumulative baselines or invent prices."""

import pytest

from harbor.models.agent.context import AgentContext, ModelUsage
from harbor.utils.cumulative_usage import CumulativeUsageTracker


@pytest.mark.parametrize(
    "field", ["n_input_tokens", "n_cache_tokens", "n_output_tokens", "cost_usd"]
)
def test_known_missing_recovered_observations_retain_each_field_baseline(field):
    tracker = CumulativeUsageTracker()
    values = []
    for value in [10, None, 30]:
        observation = AgentContext.model_validate({field: value, "model_usage": {}})
        result = tracker.advance(observation)
        values.append(getattr(result, field))
    assert values == [10, None, 20]
    assert field in result.metadata["usage_spans_gap"]
    assert sum(value for value in values if value is not None) == 30


def test_missing_fields_and_disappearing_models_preserve_independent_baselines():
    tracker = CumulativeUsageTracker()
    first = tracker.advance(
        AgentContext(
            n_input_tokens=10,
            n_output_tokens=2,
            cost_usd=0.1,
            model_usage={"v1": ModelUsage(n_input_tokens=10, cost_usd=0.1)},
        )
    )
    middle = tracker.advance(
        AgentContext(
            n_input_tokens=20,
            model_usage={"v2": ModelUsage(n_input_tokens=10, cost_usd=0.2)},
        )
    )
    last = tracker.advance(
        AgentContext(
            n_input_tokens=40,
            n_output_tokens=6,
            cost_usd=0.6,
            model_usage={
                "v1": ModelUsage(n_input_tokens=30, cost_usd=0.4),
                "v2": ModelUsage(n_input_tokens=10, cost_usd=0.2),
            },
        )
    )
    assert [first.n_input_tokens, middle.n_input_tokens, last.n_input_tokens] == [
        10,
        10,
        20,
    ]
    assert last.n_output_tokens == 4
    assert last.model_usage["v1"].n_input_tokens == 20
    assert last.model_usage["v2"].n_input_tokens == 0
    assert middle.cost_usd is None
    assert middle.model_usage["v2"].cost_usd == pytest.approx(0.2)
    assert last.cost_usd == pytest.approx(0.5)  # native interval since last known .1
    assert first.cost_usd + last.cost_usd == pytest.approx(0.6)


def test_native_cost_pricing_change_after_gap_uses_known_model_delta():
    tracker = CumulativeUsageTracker()
    tracker.advance(
        AgentContext(
            cost_usd=100,
            metadata={"cost_source": "A"},
            model_usage={"model": ModelUsage(n_input_tokens=10, cost_usd=0.1)},
        )
    )
    unknown = tracker.advance(AgentContext(model_usage={}))
    recovered = tracker.advance(
        AgentContext(
            cost_usd=400,
            metadata={"cost_source": "B"},
            model_usage={"model": ModelUsage(n_input_tokens=30, cost_usd=0.3)},
        )
    )
    assert unknown.cost_usd is None and unknown.model_usage == {}
    assert recovered.cost_usd == pytest.approx(0.2)
    assert recovered.model_usage["model"].n_input_tokens == 20
    final = tracker.advance(
        AgentContext(
            cost_usd=410,
            metadata={"cost_source": "B"},
            model_usage={"model": ModelUsage(n_input_tokens=40, cost_usd=0.4)},
        )
    )
    assert final.cost_usd == 10


def test_model_cost_unknown_does_not_erase_last_known_price_or_zero_fill_gap():
    tracker = CumulativeUsageTracker()
    tracker.advance(
        AgentContext(model_usage={"model": ModelUsage(n_input_tokens=10, cost_usd=0.1)})
    )
    gap = tracker.advance(
        AgentContext(
            model_usage={"model": ModelUsage(n_input_tokens=20, cost_usd=None)}
        )
    )
    recovered = tracker.advance(
        AgentContext(model_usage={"model": ModelUsage(n_input_tokens=30, cost_usd=0.3)})
    )
    assert gap.cost_usd is None and gap.model_usage["model"].cost_usd is None
    assert recovered.model_usage["model"].cost_usd == pytest.approx(0.2)
    assert recovered.model_usage["model"].n_input_tokens == 10


def test_explicit_new_session_resets_baselines_but_unknown_id_does_not():
    tracker = CumulativeUsageTracker()
    assert (
        tracker.advance(
            AgentContext(n_input_tokens=10), session_id="first"
        ).n_input_tokens
        == 10
    )
    assert (
        tracker.advance(AgentContext(model_usage={}), session_id=None).n_input_tokens
        is None
    )
    assert (
        tracker.advance(
            AgentContext(n_input_tokens=30), session_id="first"
        ).n_input_tokens
        == 20
    )
    assert (
        tracker.advance(
            AgentContext(n_input_tokens=7), session_id="second"
        ).n_input_tokens
        == 7
    )


def test_first_native_cost_after_model_estimates_does_not_recount_estimated_turns():
    tracker = CumulativeUsageTracker()
    first = tracker.advance(
        AgentContext(model_usage={"model": ModelUsage(n_input_tokens=10, cost_usd=0.1)})
    )
    recovered = tracker.advance(
        AgentContext(
            cost_usd=0.3,
            model_usage={"model": ModelUsage(n_input_tokens=30, cost_usd=0.3)},
        )
    )
    assert first.cost_usd == pytest.approx(0.1)
    assert recovered.cost_usd == pytest.approx(0.2)
    assert first.cost_usd + recovered.cost_usd == pytest.approx(0.3)
