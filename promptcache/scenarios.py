"""Run a workload through the prefix cache and account for every token."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List

from .cache import PrefixCache
from .pricing import PLANS, PricePlan
from .workload import SessionSpec, generate_session


@dataclass
class SessionReport:
    name: str
    turns: int
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    uncached_tokens: int = 0
    cached_cost: float = 0.0
    uncached_cost: float = 0.0
    per_turn_hit_rate: List[float] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.cache_read_tokens + self.cache_creation_tokens + self.uncached_tokens

    @property
    def hit_rate(self) -> float:
        """cache_read / (cache_read + cache_creation), the metric to track like uptime."""
        denom = self.cache_read_tokens + self.cache_creation_tokens
        return self.cache_read_tokens / denom if denom else 0.0

    @property
    def savings_pct(self) -> float:
        if self.uncached_cost == 0:
            return 0.0
        return 100.0 * (1.0 - self.cached_cost / self.uncached_cost)


def run_scenario(name: str, spec: SessionSpec, ttl_seconds: float = 300.0) -> SessionReport:
    cache = PrefixCache(ttl_seconds=ttl_seconds)
    report = SessionReport(name=name, turns=spec.turns)

    for request in generate_session(spec):
        plan: PricePlan = PLANS[request.model]
        usage = cache.serve(
            request.model, request.cacheable_blocks, request.fresh_blocks, request.at
        )
        report.cache_read_tokens += usage.cache_read_input_tokens
        report.cache_creation_tokens += usage.cache_creation_input_tokens
        report.uncached_tokens += usage.input_tokens
        report.cached_cost += plan.request_cost(usage)
        report.uncached_cost += plan.no_cache_cost(usage)

        denom = usage.cache_read_input_tokens + usage.cache_creation_input_tokens
        report.per_turn_hit_rate.append(
            usage.cache_read_input_tokens / denom if denom else 0.0
        )

    return report


def build_scenarios(turns: int) -> Dict[str, SessionSpec]:
    base = SessionSpec(turns=turns)
    return {
        "disciplined": base,
        "timestamp-injection": replace(base, timestamp_in_system=True),
        "tool-mutation": replace(base, retool_at_turn=turns // 2),
        "model-switch": replace(base, switch_model_at_turn=turns // 2),
        "ttl-expiry": replace(base, idle_before_turn=turns // 2, idle_seconds=360.0),
    }


SCENARIOS = tuple(build_scenarios(50).keys())
