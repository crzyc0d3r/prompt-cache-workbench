"""Synthetic agent-session workloads.

Every agent request is split into the two parts that matter for caching:

  * a static prefix that should never change during a session
    (system instructions, tool schemas, project context), and
  * a dynamic suffix that grows every turn
    (user messages, assistant replies, tool outputs).

A SessionSpec can also inject the classic cache-breaking mistakes so their
cost becomes measurable: per-request timestamps in the system prompt, tool
schemas mutated mid-session, model switches, and idle gaps longer than the
cache TTL.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Optional

from .cache import Block, make_block


@dataclass
class SessionSpec:
    turns: int = 50
    seconds_per_turn: float = 36.0  # 50 turns * 36 s = a 30-minute session

    # Static prefix (~20k tokens total by default).
    system_tokens: int = 4_000
    tools_tokens: int = 9_000
    context_tokens: int = 7_000
    n_tools: int = 12

    # Dynamic suffix growth per turn (~800 tokens/turn by default).
    user_tokens: int = 150
    assistant_tokens: int = 250
    tool_output_tokens: int = 400

    model: str = "sonnet-class"

    # Failure-mode injectors (None / False = disciplined behavior).
    timestamp_in_system: bool = False  # unique system prompt every request
    retool_at_turn: Optional[int] = None  # mutate a tool schema mid-session
    switch_model_at_turn: Optional[int] = None  # jump to alt_model mid-session
    alt_model: str = "small-class"
    idle_before_turn: Optional[int] = None  # insert a long pause once
    idle_seconds: float = 360.0  # longer than the default 300 s TTL


@dataclass
class TurnRequest:
    turn: int
    at: float  # simulation clock, seconds since session start
    model: str
    cacheable_blocks: List[Block]
    fresh_blocks: List[Block]


def _static_prefix(spec: SessionSpec, turn: int, now: float) -> List[Block]:
    system_content = "system-instructions-v1"
    if spec.timestamp_in_system:
        # The classic mistake: a live timestamp makes every request unique.
        system_content += f"|generated-at={now:.3f}"

    blocks = [make_block("system", spec.system_tokens, system_content)]

    per_tool = spec.tools_tokens // spec.n_tools
    for i in range(spec.n_tools):
        schema = f"tool-{i}-schema-v1"
        if (
            spec.retool_at_turn is not None
            and turn >= spec.retool_at_turn
            and i == spec.n_tools - 1
        ):
            schema = f"tool-{i}-schema-v2"  # parameters updated mid-session
        blocks.append(make_block(f"tool-{i}", per_tool, schema))

    blocks.append(make_block("project-context", spec.context_tokens, "project-context-v1"))
    return blocks


def generate_session(spec: SessionSpec) -> Iterator[TurnRequest]:
    """Yield one TurnRequest per agent turn, replaying the conversation."""
    history: List[Block] = []
    clock = 0.0

    for turn in range(spec.turns):
        if spec.idle_before_turn is not None and turn == spec.idle_before_turn:
            clock += spec.idle_seconds

        model = spec.model
        if spec.switch_model_at_turn is not None and turn >= spec.switch_model_at_turn:
            model = spec.alt_model

        cacheable = _static_prefix(spec, turn, clock) + list(history)
        fresh = [make_block(f"user-{turn}", spec.user_tokens, f"user-msg-{turn}")]

        yield TurnRequest(
            turn=turn,
            at=clock,
            model=model,
            cacheable_blocks=cacheable,
            fresh_blocks=fresh,
        )

        # After the turn completes, this turn's traffic becomes history.
        history.extend(fresh)
        history.append(
            make_block(f"assistant-{turn}", spec.assistant_tokens, f"assistant-msg-{turn}")
        )
        history.append(
            make_block(f"tool-output-{turn}", spec.tool_output_tokens, f"tool-out-{turn}")
        )
        clock += spec.seconds_per_turn
