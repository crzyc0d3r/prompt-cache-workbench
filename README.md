# prompt-cache-workbench

An offline simulator for the economics of **prompt (prefix) caching** in LLM
APIs. It replays multi-turn agent sessions through a hash-based prefix cache
with TTL eviction and accounts for every input token at the standard caching
rate card (cache reads at 0.1x the base input price, cache writes at 1.25x),
so you can see — without spending a cent — why a hot cache turns a $6 agent
session into ~$1, and why a single stray timestamp can make caching *more*
expensive than no caching at all.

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

The simulator makes each of these mistakes injectable so their cost shows up
as numbers instead of folklore. The metric it optimizes for is the one worth
tracking like uptime:

```
hit_rate = cache_read_input_tokens / (cache_read_input_tokens + cache_creation_input_tokens)
```

A disciplined 50-turn, ~30-minute session with a ~20k-token static prefix
lands in the same regime reported for production coding agents: a 90%+ hit
rate and roughly 80% lower input cost, with total input around 2M tokens.

## CODE MAP

| Path | What it does |
| --- | --- |
| `main.py` | CLI. Runs all scenarios, prints a per-scenario table (reads / writes / uncached tokens, hit rate, cost with and without caching) plus an interpretation. |
| `promptcache/cache.py` | `PrefixCache`: cumulative-hash prefix matching over request blocks, longest-live-prefix lookup, sliding TTL, model-namespaced entries. Returns `Usage` with the same three fields real APIs report. |
| `promptcache/pricing.py` | `PricePlan` rate card: base input price, 0.10x cache-read multiplier, 1.25x cache-write multiplier; per-request cached vs uncached cost. |
| `promptcache/workload.py` | Synthetic agent sessions: static prefix (system + tool schemas + project context) plus per-turn dynamic growth, with injectable failure modes (timestamp injection, mid-session tool mutation, model switch, idle gap). |
| `promptcache/scenarios.py` | Wires workloads through the cache and aggregates a `SessionReport` (token totals, hit rate, savings). Defines the five named scenarios. |
| `requirements.txt` | Empty on purpose — standard library only. |

## How a request flows

```mermaid
flowchart LR
    subgraph Workload
        SP[Static prefix<br/>system + tools + context] --> REQ[Turn request]
        H[Conversation history<br/>grows ~800 tok/turn] --> REQ
        U[New user message<br/>uncached tail] --> REQ
    end
    REQ --> PC{PrefixCache<br/>longest live prefix?}
    PC -- "hash chain matches,<br/>TTL alive" --> RD[cache_read tokens<br/>0.10x price]
    PC -- "diverged or expired" --> WR[cache_creation tokens<br/>1.25x price]
    U --> RAW[input tokens<br/>1.00x price]
    RD --> REP[SessionReport:<br/>hit rate + cost vs no-cache]
    WR --> REP
    RAW --> REP
```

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
