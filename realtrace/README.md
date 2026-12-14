# realtrace/: our eviction policy on real production traffic

## Question
Every result so far (Phases 3-7) uses synthetic traffic from `workload/make_trace.py`: Zipf
document popularity, Poisson arrivals, drift and one-off bursts that we designed. The policy
(decayed frequency, 30 s half-life) was also chosen on such traces. Does it still beat vLLM's
LRU on real traffic, and on which kind of traffic does it not?

## Data
The public Mooncake FAST'25 traces (Kimi's serving system), one hour of online requests each:

| Trace | Requests | Avg input | Avg output | Arrivals |
|---|---:|---:|---:|---|
| conversation | 12,031 | 12,035 | 343 | real timestamps |
| toolagent | 23,608 | 8,596 | 182 | real timestamps |
| synthetic | 3,993 | 15,325 | 149 | Poisson (built from public datasets) |

Each request gives its arrival time, input and output length, and the hash of every 512-token
prefix block (same hash = reusable prefix). No text is included, so these traces can only be
replayed in the simulator (`sim/`), not on the GPU.

    bash realtrace/download.sh        # into realtrace/data/ (not committed)

## How it is replayed
`mooncake_sim.py` builds the simulator's input directly from a trace: admission at arrival
(no queueing, so queue protection is inactive and our `df30qi` reduces to `df30i`), blocks held
for prefill + decode time from our Phase 3.4 cost model, 512-token blocks (the trace's own
granularity), output tokens in blocks that are never reused. Timing does not depend on the
policy, so, as in Phase 5, policies are ranked by token hit rate, not goodput.
`test_mooncake_sim.py` checks the conversion (with an unbounded cache every policy reaches the
trace's infinite-cache hit rate).

    bash realtrace/download.sh
    python -m pytest -q realtrace/test_mooncake_sim.py
    python realtrace/trace_stats.py realtrace/data/*_trace.jsonl --out results/tables/realtrace/trace_stats.md
    python realtrace/sweep_real.py realtrace/data/*_trace.jsonl --out results/tables/realtrace/sweep   # ~20 s on 10 cores
    python realtrace/plot_real.py results/tables/realtrace/sweep.csv --out results/figures/realtrace

## Results
Trace statistics ([table](../results/tables/realtrace/trace_stats.md)): footprints of 21-88 M
tokens; even an infinite cache serves only 37% (conversation), 57% (toolagent) and 65%
(synthetic) of prompt tokens. Toolagent reuse is very local (median reuse distance 67 blocks),
conversation reuse is not (median 7,949 blocks).

Policies over cache sizes of 1-33 M tokens ([tables](../results/tables/realtrace/sweep.txt),
[CSV](../results/tables/realtrace/sweep.csv)):

![change vs LRU](../results/figures/realtrace/vs_lru.png)

| Trace | Ours (df30i) vs LRU | Best fixed half-life | Segmented LRU 75% / S3-FIFO |
|---|---|---|---|
| conversation | +0.6 to -0.1 points; closes at most 4% of the LRU-to-Belady gap | 300 s: +6.2 points at 1.5 M tokens (30% of the gap), below LRU at 16 M | up to +4.2 (S3-FIFO) at small caches, down to -7.9 (SLRU) at 6 M |
| toolagent | +0.4 to 0.0 points; at most 7% | 300 s: +4.2 points at 1.5 M (29%), below LRU at 16 M | up to +2.9 / down to -6.0 |
| synthetic | -0.7 to +0.6 points | no half-life is consistently better than LRU | -1.8 to +2.7 |

![half-life sensitivity](../results/figures/realtrace/half_life.png)

- On the real traces our policy is never much worse than LRU, but it is almost never better
  either (on our synthetic traces it closed 55% of the gap, Phase 5.3).
- The half-life that works best depends on the trace and the cache size: around 300 s for
  small caches on conversation and toolagent, while at 4-16 M tokens long half-lives (600-1,800 s) fall
  below LRU. No single fixed value is safe everywhere.
- Segmented LRU and S3-FIFO help at the smallest caches and lose up to 8 points at mid sizes.

## Interpretation
_To be written by Austin._

## Limits
- No GPU runs: the traces contain no text, so goodput is not measured, only hit rate.
- Timing is fixed and taken from a cost model for a 3B model on one GPU, while the traces come
  from a large multi-node deployment; only how long blocks stay pinned depends on it.
- Arrivals are admitted immediately, so queue protection is not exercised.
- Whether a later turn reuses the previous answer is only visible through the trace's hash ids.
