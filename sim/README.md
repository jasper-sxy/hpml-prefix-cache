# sim/  (Phase 5)

Offline prefix-cache simulator. It replays the request timeline recorded in a Phase 4 block
event log (`kv_events.tsv`) with a chosen eviction policy, using the same rules as vLLM's block
pool. One replay of a 300 s run takes seconds on a CPU, so policies and parameters can be
compared before anything runs on the GPU.

| File | Content |
|---|---|
| `logtrace.py` | event log -> replayable trace: per admission, the prompt's block hashes, when it was admitted, when it needed extra blocks, the hashes of its decode blocks, when it freed its blocks |
| `policies.py` | eviction policies; each one only orders the free blocks (interface at the top of the file) |
| `simulate.py` | the simulator and its command line |
| `sweep.py` | many policies x many logs in parallel: hit rate per scenario, share of the LRU-to-Belady gap closed (mean and worst), worst change against LRU |
| `align.py` | matches each admission in a log to the request the client sent (FCFS order, checked by prompt length): arrival time, document, popularity phase; prints how long requests waited |
| `plot_sweep.py` | figures from `sweep.py`'s CSV: hit rate per scenario, half-life sensitivity, and (for a lookahead sweep) value of knowing requests in advance |
| `test_simulate.py` | unit tests: vLLM's `test_evict` scenario as a hand-written log, one small case per policy, alignment |

## What is replayed and what is decided

Kept from the real run: admission and release times, prompt block hashes, decode growth.
Decided by the simulator: how many prompt blocks hit at admission and which blocks are
evicted. The rules follow vLLM (see `docs/vllm_eviction_notes.md`): the lookup stops at the
first miss and covers at most `(n_tokens - 1) // 16` blocks; blocks in use are never evicted;
a finished request frees its blocks last-to-first, cached ones to the policy and empty ones to
the front.

Limitation: timing is fixed. A policy that hits more would finish requests earlier in reality;
the simulator does not model that, so it ranks policies by hit rate, and goodput is measured on
the GPU (Phases 6 and 7).

## Policies

| Name | Rule |
|---|---|
| `lru` | vLLM's native policy (Phase 5.1: reproduces the real runs' hits exactly) |
| `slru25`, `slru50`, `slru75` | segmented LRU: never-hit free blocks (probation) are evicted before hit ones (protected); protected holds at most 25/50/75% of all blocks, overflow is demoted to probation. Prints where victims came from. |
| `slru50g`, `slru75g` | segmented LRU plus a ghost list: hashes of the last N evicted blocks (N = number of blocks) are remembered, and content computed again while still remembered goes to protected when freed |
| `s3fifo`, `s3fifo2` | S3-FIFO (SOSP'23) adapted to the free-block pool: small FIFO (10% of blocks) that filters one-hit blocks, main FIFO with one extra round per hit, ghost list of hashes evicted from the small queue. A block moves to main after 1 hit (`s3fifo`, same signal as `slru*`) or 2 hits (`s3fifo2`, the paper's rule) |
| `lfu` | evict the free block whose hash was needed least often over the whole run (counts kept for evicted hashes too) |
| `df2`, `df10`, `df60` | decayed frequency: like `lfu`, but each count halves every 2 / 10 / 60 s, so old popularity fades |
| `oracle_pop` | reference for the gap analysis: knows how many admissions in the current popularity phase need each hash (true popularity), not when they come; needs `align.py` (run directories with `requests.jsonl`) |
| `dfNNq` | decayed frequency (half-life NN s) that also protects free blocks needed by requests already waiting in the queue (vLLM knows their hashes on arrival); needs `align.py` |
| `dfNNlaH` | oracle lookahead: decayed frequency that protects blocks needed by any admission in the next H seconds (e.g. `df30la1`); measures what H seconds of advance notice would be worth |
| `dfNNhHkK[pP]` | realistic application hints: H s before each request is sent, the application names K candidate documents (the one it uses plus K-1 it will not, like a shortlist before reranking); with `pP` only P% of requests send hints. E.g. `df30h0.5k5`, `df30h0.5k5p50`; needs `align.py` |
| `belady` | offline reference: evict the free block whose hash is needed furthest in the future (ties: deeper block first). It knows the real run's future admissions, so it is a ceiling for comparison, not a deployable policy; with prefix chains and fixed timing it is a close reference rather than a proven optimum. |

## Usage

    python -m pytest -q sim/test_simulate.py
    python sim/simulate.py results/raw/phase4_eventlog_b1600/*_log_* --policy lru,slru75,df10,df60,belady

`--blocks` defaults to each run's own `num_gpu_blocks` (from its `experiment.json`). Besides the
names above, `slruNN` (protected share NN%) and `dfNN` (half-life NN s) are accepted, e.g.
`slru60` or `df30`.

With `--policy lru`, the replay must reproduce the real run's hits (Phase 5.1 check).

## Result (Phase 5.3)

On 12 event logs, decayed frequency with a 30 s half-life closes on average 55% of the gap
between LRU and Belady (35% in the worst scenario) and is the chosen policy; segmented LRU (75%)
closes 36% and is kept as the simpler baseline. Details and limits: the Phase 5 section of the
top-level README.

    python sim/sweep.py results/raw/phase4_eventlog_b1600/*_log_* results/raw/phase5_eventlog_more/*_log_* \
        --out results/tables/phase5/sweep
    python sim/plot_sweep.py results/tables/phase5/sweep.csv --out results/figures/phase5

## Result (Phase 5.4)

Better popularity estimates could close at most 9% more of the gap (`oracle_pop`); the remaining
36% needs knowledge of upcoming requests. The waiting queue gives 10-50 ms of it (`df30q`, +0.1
points); application hints 0.5 s ahead with 5 candidates give about +0.9 points
(`df30h0.5k5`). Tables: `results/tables/phase5/gap_decomposition.txt`, `lookahead.txt`,
`hints.txt`.

    python sim/align.py results/raw/phase4_eventlog_b1600/*_log_* results/raw/phase5_eventlog_more/*_log_*
    python sim/sweep.py <logs> --policies lru,belady,df30,oracle_pop --out results/tables/phase5/gap_decomposition
    python sim/sweep.py <logs> --policies lru,belady,df30,df30q,df30la0.1,df30la0.25,df30la0.5,df30la1,df30la2,df30la5,oracle_pop \
        --out results/tables/phase5/lookahead
    python sim/plot_sweep.py results/tables/phase5/lookahead.csv --out results/figures/phase5

## Phase 6: the same policies inside vLLM

Each vLLM policy in our fork (`vllm/v1/core/evict_policy.py`: `df`, `slru`, `s3fifo`) is a
port of the policy here with the same name, and must make the same choice at every step:

| vLLM (`KV_EVICT_POLICY` + env) | simulator |
|---|---|
| `lru`, `lru_iface` | `lru` |
| `df`, half-life H, queue protection on / off | `dfHq` / `dfH` (`lfuq` / `lfu` for H = inf) |
| ... with `KV_EVICT_DF_INHERIT=1` (the default since Phase 6.4b) | the same name + `i` (`df30qi`, `df30i`, `lfuqi`) |
| `slru`, `KV_EVICT_SLRU_FRAC` = F | `slru{100F}` |
| `s3fifo`, `KV_EVICT_S3FIFO_THRESHOLD` = T | `s3fifo` (T = 1), `s3fifoT` |

Two tools check this:

- `parity.py RUN_DIR...` replays a GPU run's event log with the policy the run used and prints
  IDENTICAL when every admission gets the same hits;
- `vllm_parity.py` drives vLLM's own KV cache manager with a random workload (arrivals, a
  waiting queue, decode, frees, a fake clock) and does the same on CPU, in seconds.

Exact replay needs log v2 (Phase 6): arrivals (`W`), admissions (`D`, the time decayed
frequency uses), releases (`X`), and the order in which vLLM works: it hands out all blocks of an
admission first and gives the full ones their hash afterwards (`preg` actions here). That order
matters for policies with a ghost list: registering each block right after its allocation, as
the v1 replay did, changes S3-FIFO's choice in 2 to 54 of about 3,200 admissions per random run.

