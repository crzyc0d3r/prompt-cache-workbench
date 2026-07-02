"""prompt-cache-workbench: an offline simulator for LLM prompt (prefix) caching economics."""

from .cache import Block, PrefixCache, make_block
from .pricing import PricePlan, SONNET_CLASS, SMALL_CLASS
from .workload import SessionSpec, generate_session
from .scenarios import run_scenario, SessionReport, SCENARIOS

__all__ = [
    "Block",
    "PrefixCache",
    "make_block",
    "PricePlan",
    "SONNET_CLASS",
    "SMALL_CLASS",
    "SessionSpec",
    "generate_session",
    "run_scenario",
    "SessionReport",
    "SCENARIOS",
]
