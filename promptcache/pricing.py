"""Token pricing under the standard prompt-caching rate card.

Typical provider pricing (relative to the base input price):
  * cache read  -> 0.10x  (90% discount per cached token)
  * cache write -> 1.25x  (25% premium to persist the KV state)
  * uncached    -> 1.00x

The absolute per-million-token prices below are illustrative round numbers for
a mid-size ("sonnet-class") and a small ("small-class") model; swap in your
own rate card without touching the simulator.
"""

from __future__ import annotations

from dataclasses import dataclass

from .cache import Usage

MTOK = 1_000_000


@dataclass(frozen=True)
class PricePlan:
    name: str
    base_input_per_mtok: float
    cache_read_mult: float = 0.10
    cache_write_mult: float = 1.25

    def request_cost(self, usage: Usage) -> float:
        """Cost of one request with caching in effect."""
        base = self.base_input_per_mtok / MTOK
        return (
            usage.cache_read_input_tokens * base * self.cache_read_mult
            + usage.cache_creation_input_tokens * base * self.cache_write_mult
            + usage.input_tokens * base
        )

    def no_cache_cost(self, usage: Usage) -> float:
        """What the same request would cost with every token at full price."""
        return usage.total_input * self.base_input_per_mtok / MTOK


SONNET_CLASS = PricePlan(name="sonnet-class", base_input_per_mtok=3.00)
SMALL_CLASS = PricePlan(name="small-class", base_input_per_mtok=1.00)

PLANS = {p.name: p for p in (SONNET_CLASS, SMALL_CLASS)}
