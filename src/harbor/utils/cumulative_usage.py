"""Turn usage from cumulative observations, retaining baselines across gaps."""

from harbor.models.agent.context import AgentContext, ModelUsage

_FIELDS = ("n_input_tokens", "n_cache_tokens", "n_output_tokens", "cost_usd")


class CumulativeUsageTracker:
    def __init__(self):
        self._session_id = None
        self._reset()

    def _reset(self):
        self.totals = AgentContext()
        self._gaps: set[str] = set()
        self._cost_overlap = False
        self._reported_cost = False

    def advance(self, cumulative: AgentContext, *, session_id=None) -> AgentContext:
        if session_id is not None and session_id != self._session_id:
            self._reset()
            self._session_id = session_id
        previous = self.totals.model_copy(deep=True)
        missing, spans = set(), set()

        def difference(value, before, key):
            if value is None:
                self._gaps.add(key)
                missing.add(key)
                return None
            if key in self._gaps:
                spans.add(key)
                self._gaps.remove(key)
            return value - before if before is not None and value >= before else value

        added_models: dict[str, ModelUsage] = {}
        context = AgentContext(model_usage={})
        for field in _FIELDS:
            value = getattr(cumulative, field)
            before = getattr(previous, field)
            added = difference(value, before, field)
            if field == "cost_usd" and value is not None:
                basis_changed = (cumulative.metadata or {}).get("cost_source") != (
                    previous.metadata or {}
                ).get("cost_source")
                if (
                    self._cost_overlap
                    or (before is None and self._reported_cost)
                    or (before is not None and basis_changed)
                ):
                    added = None
            setattr(context, field, added)
            if value is not None:
                setattr(self.totals, field, value)
        previous_models = previous.model_usage or {}
        current_models = cumulative.model_usage or {}
        retained_models = dict(previous_models)
        missing_models = previous_models.keys() - current_models.keys()
        for name in missing_models:
            for field in _FIELDS:
                difference(None, None, f"model_usage.{name}.{field}")
        for name, usage in current_models.items():
            before = previous_models.get(name, ModelUsage(cost_usd=0.0))
            retained = before.model_copy(deep=True)
            values = {}
            for field in _FIELDS:
                value = getattr(usage, field)
                values[field] = difference(
                    value, getattr(before, field), f"model_usage.{name}.{field}"
                )
                if value is not None:
                    setattr(retained, field, value)
            added_models[name] = ModelUsage.model_validate(values)
            retained_models[name] = retained
        self.totals.model_usage = retained_models
        context.model_usage = added_models
        cost_from_model_usage = False
        if context.cost_usd is None:
            costs = [usage.cost_usd for usage in added_models.values()]
            if (
                costs
                and not missing_models
                and all(value is not None for value in costs)
            ):
                context.cost_usd = sum(value for value in costs if value is not None)
                cost_from_model_usage = True
        if cumulative.cost_usd is not None:
            self.totals.metadata = {
                **(self.totals.metadata or {}),
                "cost_source": (cumulative.metadata or {}).get("cost_source"),
            }
            self._cost_overlap = False
        elif context.cost_usd is not None:
            # A later native total includes costs already estimated in this gap.
            # Until that new baseline is observed, use added model estimates.
            self._cost_overlap = True
        if context.cost_usd is not None:
            self._reported_cost = True
        context.metadata = {
            **(cumulative.metadata or {}),
            "cumulative_usage_missing": sorted(missing),
            "usage_spans_gap": sorted(spans),
            "cost_from_model_usage": cost_from_model_usage,
        }
        return context
