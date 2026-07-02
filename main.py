"""CLI: replay agent sessions through the prefix-cache simulator and compare
the disciplined baseline against the classic cache-breaking mistakes.

Usage:
    python main.py                    # 50-turn (30-minute) session, all scenarios
    python main.py --turns 80         # longer session
    python main.py --ttl 60           # aggressive TTL to see expiry effects
    python main.py --scenario timestamp-injection
"""

from __future__ import annotations

import argparse

from promptcache.scenarios import SessionReport, build_scenarios, run_scenario


def fmt_tokens(n: int) -> str:
    return f"{n / 1_000_000:.3f}M" if n >= 100_000 else f"{n:,}"


def print_report_table(reports: list[SessionReport]) -> None:
    header = (
        f"{'scenario':<22}{'reads':>10}{'writes':>10}{'uncached':>10}"
        f"{'hit rate':>10}{'cost':>9}{'no-cache':>10}{'savings':>9}"
    )
    print(header)
    print("-" * len(header))
    for r in reports:
        print(
            f"{r.name:<22}"
            f"{fmt_tokens(r.cache_read_tokens):>10}"
            f"{fmt_tokens(r.cache_creation_tokens):>10}"
            f"{fmt_tokens(r.uncached_tokens):>10}"
            f"{r.hit_rate * 100:>9.1f}%"
            f"{r.cached_cost:>8.2f}$"
            f"{r.uncached_cost:>9.2f}$"
            f"{r.savings_pct:>8.1f}%"
        )


def print_interpretation(reports: list[SessionReport]) -> None:
    by_name = {r.name: r for r in reports}
    base = by_name.get("disciplined")
    if base is None:
        return
    print()
    print(
        f"Disciplined session: {base.hit_rate * 100:.1f}% hit rate, "
        f"{fmt_tokens(base.total_tokens)} input tokens, "
        f"${base.cached_cost:.2f} vs ${base.uncached_cost:.2f} uncached "
        f"({base.savings_pct:.0f}% saved)."
    )
    ts = by_name.get("timestamp-injection")
    if ts is not None and ts.savings_pct < 0:
        print(
            "Timestamp injection produced a NEGATIVE saving of "
            f"{ts.savings_pct:.0f}%: every request re-writes the prefix at the "
            "1.25x write premium, so broken caching costs more than no caching."
        )
    for name in ("tool-mutation", "model-switch", "ttl-expiry"):
        r = by_name.get(name)
        if r is not None:
            delta = base.hit_rate - r.hit_rate
            print(
                f"{name}: hit rate {r.hit_rate * 100:.1f}% "
                f"({delta * 100:+.1f} pts vs disciplined), savings {r.savings_pct:.0f}%."
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turns", type=int, default=50, help="agent turns per session")
    parser.add_argument("--ttl", type=float, default=300.0, help="cache TTL in seconds")
    parser.add_argument(
        "--scenario",
        choices=sorted(build_scenarios(2).keys()) + ["all"],
        default="all",
        help="which workload to run",
    )
    args = parser.parse_args()

    specs = build_scenarios(args.turns)
    if args.scenario != "all":
        specs = {args.scenario: specs[args.scenario]}

    reports = [run_scenario(name, spec, ttl_seconds=args.ttl) for name, spec in specs.items()]

    print(
        f"Replaying {args.turns}-turn agent sessions "
        f"(~20k-token static prefix, ~800 tokens of new history per turn, TTL {args.ttl:.0f}s)\n"
    )
    print_report_table(reports)
    print_interpretation(reports)


if __name__ == "__main__":
    main()
