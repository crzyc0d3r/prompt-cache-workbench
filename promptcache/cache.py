"""Hash-based prefix cache with TTL, modeled after provider-side prompt caching.

The cache never stores text. It stores cumulative hashes of the block sequence
that makes up a request prefix, exactly like the token-sequence hashing that
inference providers use: if anything upstream changes (a timestamp, a reordered
tool schema, a swapped model), the cumulative hash diverges and every
downstream entry is a miss.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class Block:
    """A contiguous chunk of the prompt: system text, a tool schema, a message."""

    label: str
    tokens: int
    content_hash: str


def make_block(label: str, tokens: int, content: str) -> Block:
    """Build a Block whose identity is a hash of its (simulated) content."""
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
    return Block(label=label, tokens=tokens, content_hash=digest)


@dataclass
class CacheEntry:
    tokens: int  # cumulative prompt tokens covered by this prefix boundary
    expires_at: float  # simulation-clock time (seconds)


@dataclass
class Usage:
    """Per-request accounting, mirroring the fields real APIs return."""

    cache_read_input_tokens: int
    cache_creation_input_tokens: int
    input_tokens: int  # uncached tail (tokens after the last cache breakpoint)

    @property
    def total_input(self) -> int:
        return (
            self.cache_read_input_tokens
            + self.cache_creation_input_tokens
            + self.input_tokens
        )


class PrefixCache:
    """Longest-live-prefix matcher with sliding TTL.

    Entries are keyed by (model, cumulative_hash) because caches are
    model-specific: switching models mid-session lands in an empty namespace.
    Every hit refreshes the TTL of the matched chain (a hot cache stays hot).
    """

    def __init__(self, ttl_seconds: float = 300.0) -> None:
        self.ttl = float(ttl_seconds)
        self._entries: Dict[Tuple[str, str], CacheEntry] = {}

    @staticmethod
    def prefix_boundaries(blocks: Sequence[Block]) -> List[Tuple[str, int]]:
        """Cumulative (hash, token_count) at each block boundary; order-sensitive."""
        rolling = hashlib.sha256()
        out: List[Tuple[str, int]] = []
        total = 0
        for block in blocks:
            rolling.update(block.content_hash.encode("utf-8"))
            total += block.tokens
            out.append((rolling.hexdigest(), total))
        return out

    def serve(
        self,
        model: str,
        cacheable_blocks: Sequence[Block],
        fresh_blocks: Sequence[Block],
        now: float,
    ) -> Usage:
        """Serve one request at simulation time ``now``.

        cacheable_blocks: static prefix plus conversation history (everything
            upstream of the cache breakpoint).
        fresh_blocks: the brand-new tail (this turn's user message); billed as
            regular input and only becomes cacheable once it is history.
        """
        boundaries = self.prefix_boundaries(cacheable_blocks)
        total_cacheable = boundaries[-1][1] if boundaries else 0

        # Longest live prefix wins.
        read_tokens = 0
        for cum_hash, tokens in reversed(boundaries):
            entry = self._entries.get((model, cum_hash))
            if entry is not None and entry.expires_at >= now:
                read_tokens = tokens
                break

        creation_tokens = total_cacheable - read_tokens

        # Auto-caching: advance/refresh breakpoints for the whole chain.
        expiry = now + self.ttl
        for cum_hash, tokens in boundaries:
            self._entries[(model, cum_hash)] = CacheEntry(tokens, expiry)

        fresh_tokens = sum(b.tokens for b in fresh_blocks)
        return Usage(
            cache_read_input_tokens=read_tokens,
            cache_creation_input_tokens=creation_tokens,
            input_tokens=fresh_tokens,
        )

    def evict_expired(self, now: float) -> int:
        """Drop expired entries; returns how many were evicted."""
        dead = [k for k, e in self._entries.items() if e.expires_at < now]
        for key in dead:
            del self._entries[key]
        return len(dead)

    def __len__(self) -> int:
        return len(self._entries)
