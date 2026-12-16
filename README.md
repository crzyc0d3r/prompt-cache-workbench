# Prompt caching and token costs

Simulate the cost of prompt caching across a multi-turn agent session.
The simulator charges 0.1 times the base input price for a cache read
and 1.25 times that price for a write. Compare a stable prompt prefix
with one that includes a changing timestamp to see when caching saves
money and when it adds cost. All calculations run offline.

## Why this exists

Every turn of an agentic workflow re-sends the whole conversation: system
instructions, tool schemas, project context, and all prior messages. A
20,000-token static prefix over 50 turns is ~1M tokens of redundant prefill.
Providers solve this with prefix caching: the KV state of a previously seen
prompt prefix is stored and re-used, keyed by a hash of the exact token
sequence. That hash is exact and order-sensitive, which makes caching an
architectural discipline rather than a toggle:

- **Static-before-dynamic layout.** System prompt, tool definitions, and
  reference context first; growing conversation history last.
- **Never mutate upstream of the breakpoint.** A timestamp in the system
  prompt, a re-sorted tool schema, or a tool added mid-session changes the
  hash and invalidates everything downstream.
- **Caches are model-specific.** Switching models mid-session rebuilds the
  prefix from scratch.
- **TTL matters.** Entries expire (5 minutes by default here); each hit
  refreshes the clock, so steady traffic keeps the cache warm and an idle gap
  silently resets it.

The simulator tracks the share of cache-eligible tokens served by reads.
Let $`R`$ be the number of tokens read from the cache and $`W`$ the number
written to it. Uncached tokens do not enter the denominator.

```math
\mathrm{hit\ rate} = \frac{R}{R+W}
```

When there are no reads or writes, the report returns zero.

A disciplined 50-turn, ~30-minute session with a ~20k-token static prefix
lands in the same regime reported for production coding agents: a 90%+ hit
rate and roughly 80% lower input cost, with total input around 2M tokens.

## Code map

| Path | What it does |
| --- | --- |
| `main.py` | CLI. Runs all scenarios, prints a per-scenario table (reads / writes / uncached tokens, hit rate, cost with and without caching) plus an interpretation. |
| `promptcache/cache.py` | `PrefixCache`: cumulative-hash prefix matching over request blocks, longest-live-prefix lookup, sliding TTL, model-namespaced entries. Returns `Usage` with the same three fields real APIs report. |
| `promptcache/pricing.py` | `PricePlan` rate card: base input price, 0.10x cache-read multiplier, 1.25x cache-write multiplier; per-request cached vs uncached cost. |
| `promptcache/workload.py` | Synthetic agent sessions: static prefix (system + tool schemas + project context) plus per-turn dynamic growth, with injectable failure modes (timestamp injection, mid-session tool mutation, model switch, idle gap). |
| `promptcache/scenarios.py` | Wires workloads through the cache and aggregates a `SessionReport` (token totals, hit rate, savings). Defines the five named scenarios. |
| `requirements.txt` | Empty on purpose — standard library only. |

## How a request flows

![Prompt caching and token costs · Architecture and data flow](docs/architecture.svg)

## Run it

```bash
python main.py                          # all five scenarios, 50-turn session
python main.py --turns 80               # longer session
python main.py --ttl 60                 # short TTL: watch expiry bite
python main.py --scenario tool-mutation # a single scenario
```

Scenarios:

- `disciplined` — stable prefix, append-only history (the baseline).
- `timestamp-injection` — a live timestamp in the system prompt; 0% hit rate
  and *negative* savings, because every request pays the 1.25x write premium.
- `tool-mutation` — one tool schema changes mid-session; everything downstream
  of that tool is invalidated once and must be rebuilt.
- `model-switch` — swap to a cheaper model mid-session; the new model's cache
  namespace is empty, so the entire prefix is re-written.
- `ttl-expiry` — a 6-minute idle gap against a 5-minute TTL; the warm cache
  silently disappears and one turn pays full rebuild cost.

No API keys, GPUs, or network access required. If you later want to verify
against a real provider, compare the simulator's three counters with the
`cache_creation_input_tokens`, `cache_read_input_tokens`, and `input_tokens`
fields in your API responses (set any credentials via placeholder env vars
such as `LLM_API_KEY=<your-key>`; the simulator itself never uses them).

## Related open-source work

- [vLLM automatic prefix caching](https://github.com/vllm-project/vllm) —
  server-side hash-block prefix reuse this simulator mirrors.
- [SGLang RadixAttention](https://github.com/sgl-project/sglang) — radix-tree
  prefix sharing across requests.
- [LMCache](https://github.com/LMCache/LMCache) — KV-cache offloading and
  reuse across engines.
