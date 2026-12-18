# Experiment log, Phases 1-7.6

The phase-by-phase record of the project: every experiment, its config, its tables and the
notes taken at the time. The [README](../README.md) is the summary for graders; this file keeps the
detail behind it. Paths are relative to the repository root.

We study prefix-cache eviction in vLLM under a fixed KV-cache budget, and test whether a
workload-aware policy improves goodput over vLLM's native LRU eviction. Our policy, built into
our vLLM fork, ranks cached blocks by a decayed count of how often requests ask for them (30 s
half-life), and keeps the blocks that waiting requests need until last. On held-out traces it
raises peak goodput by 2.3-4.1% over LRU in every scenario and on every trace (6-14% in
overload), at +67 us of CPU per scheduler step and with unchanged answer accuracy (Phase 7).
The gain holds on three more models, Llama-3.2-3B, Phi-4-mini and Qwen2.5-7B: +3.0-6.7% peak
goodput, again on every trace (Phase 7.6).


[Real production traces](../realtrace/README.md): the policies replayed on the public Mooncake
traces (Kimi), over cache sizes of 1-33 M tokens.
[Supplementary GPU experiments](../results/supplement/README.md) cover burst traffic, drift, serial output agreement and scheduler CPU time.

## Status
- [x] Phase 1: vLLM running with a capped KV cache; prefix-cache smoke test passed
- [x] Phase 2: document pool, trace generator, replay client, metrics, server sampling,
      one-click runner, W&B upload
- [ ] Phase 3: SLO calibration (3.1), one-off traffic (3.2), load sweeps (3.3), profiling (3.4) and
      correctness baseline (3.5) done; team checkpoint (3.6) open
- [x] Phase 4: eviction path read (notes), opt-in block event log in our fork, checked
      against /metrics, overhead below 1%
- [x] Phase 5: offline simulator (reproduces vLLM's LRU exactly), 14 policies on 12 logs;
      chosen: decayed frequency, 30 s half-life; gap analysis (popularity vs timing) and
      application hints (+~1 point, optional)
- [x] Phase 6: pluggable eviction in our vLLM fork (`KV_EVICT_POLICY`): our method and two
      comparison policies (segmented LRU, S3-FIFO); every GPU run matches the simulator block by block;
      vLLM tests, answer quality and CPU cost checked; first comparison under load
- [x] Phase 7: held-out experiments, 233 GPU runs on test traces (3 seeds, paired): peak
      goodput, drift guardrails, GPU ablation, caching off, SQuAD; cross-model validation
      (7.6): LRU against ours on Llama-3.2-3B, Phi-4-mini and Qwen2.5-7B, 153 more runs
- [ ] Phase 8: analysis, demo, report

## Environment (tested)
| Item | Value |
|---|---|
| GPU | NVIDIA RTX 4080 SUPER 32 GB (AutoDL), driver 580 |
| vLLM | 0.33.0 (tag `v0.33.0`, commit `4ba787e`), editable install of our fork, see below |
| PyTorch | 2.14.0+cu130 |
| Python | 3.12 (conda env `vllm`), plus matplotlib, pyyaml |
| Model | Qwen/Qwen2.5-3B-Instruct (all phases); Llama-3.2-3B-Instruct, Phi-4-mini-instruct, Qwen2.5-7B-Instruct (Phase 7.6) |

## Known issues
- If the system `nvcc` is older than CUDA 12.8, FlashInfer's sampler JIT build fails
  (`nvcc fatal: Unknown option '--compress-mode=size'`). Fix: `export VLLM_USE_FLASHINFER_SAMPLER=0`
  (the launch script and the experiment runner set it).
- On AutoDL: use `source /etc/network_turbo` for GitHub/Hugging Face, and
  `unset http_proxy https_proxy` before pip or local HTTP requests.
- W&B is not reachable from the AutoDL server (HTTP 403). Experiments save everything locally;
  `client/upload_wandb.py` uploads them from any machine that can reach W&B.
- Run only one vLLM server per GPU. The experiment runner stops any running server first.
- `bash: fork: Resource temporarily unavailable` means the container's process limit is full,
  usually leftover processes from earlier vLLM servers. Restart the instance; the runner now
  stops each server together with all of its child processes.

## vLLM from our fork
vLLM is our fork `jasper-sxy/vllm`, branch `prefix-evict` (created from tag `v0.33.0`, commit
`4ba787e`), checked out as the submodule `third_party/vllm` and installed in editable mode: Python
imports the source in `third_party/vllm/vllm`, so changes take effect when the server restarts.
The compiled CUDA/Rust parts come from the official 0.33.0 wheel (no local compilation).
The folder is `third_party/vllm` rather than `vllm` so that `import vllm` never picks up the
repository folder itself.

```bash
git clone --recurse-submodules https://github.com/jasper-sxy/hpml-prefix-cache.git
cd hpml-prefix-cache
pip download vllm==0.33.0 --no-deps -d /path/to/wheels           # official wheel: compiled parts
cd third_party/vllm
python -c "import tomllib; print(tomllib.load(open('pyproject.toml','rb'))['build-system']['requires'])"
pip install setuptools-rust setuptools-scm cmake ninja jinja2 wheel  # build requirements except torch
SETUPTOOLS_SCM_PRETEND_VERSION=0.33.0 VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_LOCATION=$(ls /path/to/wheels/vllm-0.33.0-*.whl) \
pip install -e . --no-deps --no-build-isolation
python -c "import vllm.v1.core.block_pool as bp; print(bp.__file__)"   # -> .../third_party/vllm/vllm/...
```
Roll back to the plain release with
`pip install --force-reinstall --no-deps /path/to/wheels/vllm-0.33.0-*.whl`.
The experiment runner records the fork commit (with `-dirty` for uncommitted changes) and the model
revision in each run's `experiment.json`.

The fork chooses the eviction policy of the GPU prefix cache from environment variables read
when the server starts (an experiment config sets them with `policy:` and `env:`):

| `KV_EVICT_POLICY` | Policy | Parameters (defaults) |
|---|---|---|
| unset or `lru` | vLLM's own LRU, code path unchanged | |
| `df` | **ours**: decayed frequency + waiting-queue protection | `KV_EVICT_HALF_LIFE` (30 s; `inf` = LFU), `KV_EVICT_QUEUE_PROTECT` (1), `KV_EVICT_DF_INHERIT` (1) |
| `slru` | segmented LRU (our midterm design) | `KV_EVICT_SLRU_FRAC` (0.75) |
| `s3fifo` | S3-FIFO (Yang et al., SOSP'23), adapted to a free-block pool | `KV_EVICT_S3FIFO_THRESHOLD` (1) |
| `lru_iface` | LRU rewritten on the policy interface (tests only) | |

`KV_EVENT_LOG=<path>` additionally writes the block event log (Phase 4, format v2 since Phase 6).
Design and hook points: [`docs/vllm_eviction_notes.md`](../docs/vllm_eviction_notes.md).

## Pipeline
```
workload/build_doc_pool.py   -> workload/data/<model>/docs_{dev,test}.jsonl   WikiText-103 prefixes as token IDs
workload/make_trace.py       -> workload/traces/<model>/<trace>.jsonl          Zipf popularity, Poisson arrivals,
                                                                                popularity drift, one-off bursts
client/run_experiment.py configs/<exp>.yaml                                    on the GPU server; per run:
    restart vLLM (empty cache) -> client/replay.py -> client/metrics.py -> client/plot_run.py
    -> results/raw/<exp>/<label>_rep<k>_<time>/                               self-contained run directory
client/upload_wandb.py results/raw/<exp>                                       on any machine that reaches W&B
```
Generated data, traces, and raw results are not in git; they are reproducible from the scripts
and seeds. The document pool for Qwen2.5-3B (seed 0, 100 dev + 100 test, 2048 tokens) has
`token_digest` `0274c44d8d4065e1`.

## Quick start
```bash
# on the GPU server (conda env vllm)
python workload/build_doc_pool.py --model Qwen/Qwen2.5-3B-Instruct
python workload/make_trace.py                                    # stable popularity
python workload/make_trace.py --drift-at 0.5                     # re-rank documents halfway
python workload/make_trace.py --burst-at 0.5 --burst-size 20     # one-off burst halfway
python client/run_experiment.py configs/phase2_three_scenarios.yaml   # inside screen, ~20 min
python client/metrics.py results/raw/phase2_three_scenarios           # comparison table

# on a machine that reaches W&B, after copying results/raw/<exp> there
python client/upload_wandb.py results/raw/phase2_three_scenarios
```
Manual alternative: `bash scripts/start_server.sh` in one screen, then
`python client/replay.py --trace <trace>` and `python client/metrics.py <run_dir>`.

## Service-level objectives (frozen in Phase 3.1)
A request meets the SLO when **TTFT <= 300 ms and TPOT <= 35 ms**; goodput counts only such
requests. Both limits are about 3x the median latency with prefix caching off at low load
(1 request/s, 3 runs, `configs/phase3_calibration.yaml`): TTFT p50 96.6 ms, TPOT p50 11.0 ms.
At that load every request meets them (TTFT p99 about 202 ms, TPOT p99 14.3 ms), so misses at
higher load come from queueing or preemption. Goodput is computed afterwards from the
per-request records, so any run can be re-scored without re-running it. Phase 2 results used
the provisional 500 ms / 50 ms.

## Results

### Phase 1: prefix-cache smoke test
Qwen2.5-3B, 800 KV blocks (12,800 tokens), one ~2,300-token shared prefix.

| Request | Prefix cache ON | Prefix cache OFF |
|---|---|---|
| A: doc1 + q1 (cold) | 201.7 ms | 200.1 ms |
| B: doc1 + q2 (reuse) | 59.4 ms | 189.2 ms |
| C: doc2 + q1 (cold) | 186.2 ms | 186.4 ms |
| Prefix-cache hit tokens | 2,288 (143 full blocks) | 0 |

### Phase 2: native LRU on three scenarios
Qwen2.5-3B, 800 KV blocks (12,800 tokens = 12 prefixes of 1,024 tokens), 80 documents,
Zipf alpha 0.9, 2 requests/s for 300 s, 64 output tokens, provisional SLO TTFT 500 ms /
TPOT 50 ms, one run each. Config: `configs/phase2_three_scenarios.yaml`.

| Scenario | Requests | Request hit rate | Ideal (infinite cache) | TTFT p50 | TTFT p99 | SLO met | Goodput | Preemptions |
|---|---|---|---|---|---|---|---|---|
| stable | 595 | 43.5% | 87.2% | 92.9 ms | 166.3 ms | 100.0% | 1.99 req/s | 0 |
| drift (re-rank at 150 s) | 595 | 42.9% | 87.2% | 93.5 ms | 162.5 ms | 100.0% | 1.99 req/s | 0 |
| burst (20 one-off docs at 150 s) | 615 | 41.1% | 84.4% | 93.9 ms | 242.5 ms | 99.2% | 2.04 req/s | 1 |

Findings:
- LRU reuses about half of the requests that could reuse a prefix, in all three scenarios.
- A hit cuts TTFT p50 from 97 ms to 42 ms (stable run). At 2 requests/s almost every request
  meets the provisional SLO, so goodput equals throughput; Phase 3 raises the load.
- Drift and one-off bursts barely change LRU's hit rate: with room for 12 prefixes, LRU only
  remembers the last 10-15 s of traffic, so it loses hot prefixes all the time, not just at events.
- The burst caused one preemption and about 5 SLO misses: 800 blocks hold only about 11
  concurrent requests. Phase 3 must size the KV budget together with the load so that
  preemption does not hide the effect of eviction.
- Runs are deterministic: the automated runner reproduced the manual runs' hit rates exactly
  (0.4353 stable, 0.4286 drift), and so did the editable install of our fork
  (`configs/fork_check.yaml`: hit rate 0.4353, TTFT p50 93.8 ms vs. 92.9 ms).

### Phase 3.1: SLO calibration and measurement cross-check
Prefix caching off, 800 KV blocks, 1 request/s for 300 s, 64 output tokens. Our client replays
the WikiText trace (token-ID prompts, ~1,042 tokens); `vllm bench serve` sends 300 random
1,040-token text prompts at the same rate.

| Metric | Our client (3 runs) | vllm bench serve |
|---|---|---|
| TTFT p50 | 96.6-96.7 ms | 111.1 ms |
| TTFT p99 | 201.6-204.5 ms | 173.3 ms |
| TPOT p50 | 11.0 ms | 10.5 ms |
| TPOT p99 | 14.3 ms | 14.2 ms |
| Requests meeting SLO | 100% | 100% |

The three runs agree within 0.1%. Per-token metrics agree with vLLM's own benchmark within 5%.
Its median TTFT is 15% higher; it sends text that the server must tokenize first (random-token
text may also re-tokenize to more than 1,040 tokens), while our client sends token IDs.

### Phase 3.2: continuous one-off traffic
800 KV blocks, 2 requests/s, native LRU (`configs/phase3_oneoff_check.yaml`). With
`--oneoff-frac f`, each arrival asks, with probability f, about a document that is never asked
about again (2,000 dev one-off documents, same rate overall). One-off requests never hit, and
they push regular prefixes out: the hit rate of regular requests drops from 43.5% (f = 0) to
29.2% (f = 0.15) and 29.0% (f = 0.3). We use f = 0.3 as the main one-off scenario.

### Phase 3.3: load sweeps with native LRU
108 runs, one per point, dev documents, 300 s each. Main budget 1600 KV blocks (25,600 tokens,
about 24 prefixes of 1,024 tokens); 800 blocks as the tight-memory case. Stable-family curves
run at 6-16 requests/s, 30%-one-off curves at 6-12 (configs `phase3_sweep_*`,
`phase3_scenarios_b1600`, `phase3_sensitivity_b1600*`; tables in `results/tables/phase3/`).
"Busy" = highest rate where LRU still meets the SLO for at least 95% of requests; "near
collapse" = the first rate below 95%. These are the proposed operating points for Phase 7.

| Configuration (1600 blocks unless noted) | Request hit rate | Peak goodput (req/s @ rate) | Busy / near collapse (req/s) |
|---|---|---|---|
| caching off | 0 | 5.9 @ 8 | - |
| stable | 56-58% | 12.8 @ 14 | 12 / 14 |
| 30% one-off | 31-32% | 9.0 @ 10 | 8 / 10 |
| drift (re-rank at 150 s) | 56-59% | 12.7 @ 14 | 12 / 14 |
| burst (20 one-off docs at 150 s) | 55-58% | 12.2 @ 14 | 10 / 12 |
| drift + 30% one-off | 31-32% | 9.0 @ 10 | 8 / 10 |
| stable, alpha 0.6 | 40-41% | 9.6 @ 10 | 10 / 12 |
| stable, alpha 1.2 | 73-75% | 18.6 @ 20 | 18 / 20 |
| 30% one-off, alpha 0.6 | 21-22% | 7.6 @ 8 | 8 / 10 |
| 30% one-off, alpha 1.2 | 44-45% | 10.5 @ 12 | 10 / 12 |
| stable, prefix 512 | 72-75% | 24.0 @ 24 (no knee) | 24 / - |
| 30% one-off, prefix 512 | 41-42% | 19.7 @ 20 (no knee) | 20 / - |
| stable, prefix 2048 | 41-43% | 3.8 @ 5 | 2 / 3 |
| 30% one-off, prefix 2048 | 20-23% | 2.9 @ 4 | - / 2 |
| 800 blocks: caching off | 0 | 4.7 @ 6 | - |
| 800 blocks: stable | 40-43% | 7.0 @ 8 | 6 / 8 |
| 800 blocks: 30% one-off | 20-21% | 5.6 @ 6 | 4 / 6 |

![KV budget](../results/figures/phase3/budget.png)
![Hit rate vs peak goodput](../results/figures/phase3/hit_vs_goodput.png)

More figures: [`scenarios_b1600.png`](../results/figures/phase3/scenarios_b1600.png),
[`alpha_b1600.png`](../results/figures/phase3/alpha_b1600.png), [`prefix_b1600.png`](../results/figures/phase3/prefix_b1600.png),
timelines of drift and burst at 12 requests/s ([`timeline_drift_r12.png`](../results/figures/phase3/timeline_drift_r12.png),
[`timeline_burst_r12.png`](../results/figures/phase3/timeline_burst_r12.png)).

Findings:
- Prefix caching more than doubles peak goodput at 1600 blocks (5.9 -> 12.8 req/s) and adds 49%
  at 800 blocks (4.7 -> 7.0): more memory pays off mainly through more cached prefixes.
- 30% one-off traffic cuts LRU's peak by 30% (12.8 -> 9.0); the hit rate of regular requests
  falls from about 57% to about 45%. This is the loss a workload-aware policy can try to recover.
- Drift does not hurt LRU: its hit rate is the same before and after the re-rank (56-59%),
  because new hot documents are cached within seconds. Drift is therefore a guardrail for the
  new policy, not a weakness of LRU. A 20-request burst costs 3-6% of goodput near the knee,
  mostly through the extra prefill load (hits slow down as well), not through eviction.
- For 1024-token prefixes at 1600 blocks, peak goodput rises monotonically with the hit rate;
  goodput ~ 1 / (0.0142 + 0.155 (1 - h)) fits all seven configurations within 7%.
- Prefix 512 shows no knee up to 24 (stable) and 20 (one-off) requests/s. Prefix 2048 reaches
  the knee at 2-3 requests/s, partly because the TTFT SLO was calibrated with 1,024-token
  prompts (a 2,048-token cold prefill alone is close to 300 ms); to be settled at checkpoint 3.6.

### Phase 3.4: profiling
Details, scripts and caveats: [`profiling/README.md`](../profiling/README.md).
- Request time (vLLM /metrics): a hit cuts the mean prefill from 89 to 54 ms at low load; near
  the knee, SLO misses come mostly from queueing (queue p99 about 600 ms).
- Cost of one engine step (Nsight Systems, 12 req/s): GPU time = 9.6 ms + 61.5 ms per 1,000
  prefill tokens + 0.17 ms per decoding request (R^2 = 1.00); GEMMs are about 82% of kernel time,
  attention about 13%.
- Decode is memory-bound at about 87% of DRAM bandwidth, prefill compute-bound at 80-90% of the
  BF16 peak: little is left to gain per token, so avoiding recomputation is the main lever.
- At 12 req/s the GPU is busy about 98% of the time; the knee near 14 req/s is GPU throughput.
  One prefix miss costs about 64 ms of GPU time, and every request decoding in that step waits.

### Phase 3.5: correctness and quality
Temperature 0, 64 output tokens, 1600 blocks (`configs/phase3_correctness.yaml`,
`configs/phase3_qa.yaml`; details in [`eval/README.md`](../eval/README.md)). Reference: caching
off, one request at a time. `client/replay.py` now records every run's generated token IDs.

| Condition | Outputs identical to the reference | SQuAD accuracy (50 questions)* |
|---|---|---|
| caching off, one at a time, run again | 100% | 82.0% |
| LRU, one at a time | 64% of hits, 100% of misses | 82.0% |
| caching off, 6 req/s | 61% | 82.0% (200 requests) |
| LRU, stable, 12 req/s | 61% (hits 62%, misses 60%) | 81.5% (200 requests) |
| LRU, 30% one-off, 10 req/s | 60% | - |

\* Scored as fixed in Phase 7.6: each output is cut at the model's first end-of-sequence token
before scoring (the replay ignores end tokens so that every request produces 64 tokens). The first
scoring, without the cut, gave 77.5-78% here; all SQuAD numbers in this README use the fixed rule
(`results/tables/qa_rescored.txt`).

- The reference is exactly reproducible. Reusing cached KV and batching with other requests each
  change about 4 in 10 outputs, almost always as a different but plausible continuation after
  20-35 identical tokens (a near-tie between the top two tokens flips under a slightly different
  floating-point order); about 3% of requests diverge within the first 8 tokens.
- Under load, batching dominates: hits and misses match the reference equally often.
- QA accuracy is unchanged in every condition: the wording changes, the answers do not.
- Phase 6 criteria for the new policy, on the same traces: identical share not below LRU's (61%,
  about +-1 point), no more early divergences, SQuAD accuracy unchanged; unit tests of the block
  pool remain the main correctness check. Outcome in Phase 6: early divergences and SQuAD
  accuracy met; the identical share is 58-59% for our policy, which one request at a time gives
  exactly LRU's outputs: it hits more often, and a hit itself changes some outputs.

### Phase 4: block event log
How vLLM evicts prefix-cache blocks is written up in
[`docs/vllm_eviction_notes.md`](../docs/vllm_eviction_notes.md). Our fork now has an opt-in block
event log (`KV_EVENT_LOG`, off by default; format and tools in [`eventlog/`](../eventlog/README.md)).
Runs: 1600 blocks, native LRU, busy rates from Phase 3 (`configs/phase4_eventlog_b1600.yaml`).

- The log is complete: in all three runs (about 9,500 requests) prompt and hit tokens summed from
  the log equal `/metrics` exactly, every request's hit tokens equal 16 x its block hits, and every
  evicted hash matches its registration.
- Overhead is below 1%: goodput is identical with the log on and off (7.771 and 11.589 req/s),
  latency percentiles change by -0.2% to +1.0%. A 300 s run writes about 43 MB.

| | stable, 12 req/s | 30% one-off, 8 req/s | drift, 12 req/s |
|---|---|---|---|
| token hit rate | 56.4% | 31.6% | 56.4% |
| hits on blocks still in use by another request | 66% | 51% | 66% |
| missed prompt tokens that had been cached, then evicted | 94% | 52% | 94% |
| evicted prompt blocks needed again later | 96% | 53% | 96% |
| ... of those never hit while cached | 95% | 45% | 95% |
| ... of those hit at least once | 97% | 96% | 97% |
| median time a freed block survives in the free queue | 1.7 s | 2.3 s | 1.7 s |
| median time until evicted content is needed again | 5.8 s | 9.3 s | 5.9 s |

- LRU forgets within about 2 s, but content is needed again after about 6 s. In the stable trace
  almost every miss is content we had and lost (only about 6% are first accesses of the 100 dev
  documents), and almost everything LRU evicts comes back. (We first concluded that a different
  victim choice had little to gain here; the Belady reference in Phase 5.2 shows otherwise: what
  matters is how soon a block comes back, and Belady hits 27% more tokens than LRU.)
- With 30% one-off traffic, 47% of evicted prompt blocks never come back, and a hit while cached
  separates them well: 96% of blocks hit at least once come back, against 45% of never-hit
  blocks. This supports the segmented LRU planned for Phase 6 (evict never-hit blocks first);
  the 45% that do come back is the cost, so the protected share is tuned in the Phase 5
  simulator.
- Two thirds of the hits in the stable trace are on blocks another request is still using, which
  no eviction policy can affect; a policy only acts on the hits from the free queue and on the
  misses.
- Drift behaves like the stable trace: a 2 s memory follows a new popularity ranking at once,
  as Phase 3 found.
- Tails go first: the median evicted prompt block is block 33 of a 64-block document; first
  blocks are 1.5% of evictions.
- Generated tokens are cached too (12% of evictions in the stable run) and are never hit in our
  single-turn workload. We note this but do not build the policy on it, since multi-turn chat
  reuses them.

### Phase 5: offline simulator and policy selection
The simulator ([`sim/`](../sim/README.md)) replays the request timeline of a block event log
(admissions, releases, decode growth) and lets a policy decide hits and evictions with vLLM's
rules. With LRU it reproduces vLLM exactly: hit tokens are identical in all three Phase 4 logs
and no admission gets a different hit count. Policies were compared on 12 LRU event logs (the
three from Phase 4 and nine from `configs/phase5_eventlog_more.yaml`, all passing the log
checks), each replayed at its own budget; dev traces (seed 0) only.

![Simulated hit rate per scenario](../results/figures/phase5/sim_hit_rate_by_scenario.png)
![Half-life sensitivity](../results/figures/phase5/sim_half_life.png)

| Token hit rate | LRU | segmented LRU 75% | decayed frequency, 30 s | Belady (offline) |
|---|---|---|---|---|
| stable, 12 req/s | 56.4% | 60.5% | 64.0% | 71.3% |
| drift once, 12 req/s | 56.4% | 60.5% | 63.0% | 71.3% |
| drift every 60 s, 12 req/s | 56.6% | 61.0% | 61.9% | 71.6% |
| burst, 10 req/s | 55.5% | 61.1% | 64.7% | 72.9% |
| 30% one-off, 8 req/s | 31.6% | 39.3% | 41.8% | 46.7% |
| drift + 30% one-off, 8 req/s | 31.5% | 38.9% | 40.7% | 46.6% |
| stable, alpha 0.6, 10 req/s | 39.3% | 42.5% | 46.8% | 57.6% |
| 30% one-off, alpha 0.6, 8 req/s | 20.9% | 25.1% | 29.1% | 36.6% |
| stable, alpha 1.2, 18 req/s | 73.9% | 77.1% | 78.7% | 82.1% |
| 30% one-off, alpha 1.2, 10 req/s | 44.2% | 49.7% | 52.0% | 54.5% |
| stable, 800 blocks, 6 req/s | 38.3% | 43.4% | 46.7% | 53.9% |
| 30% one-off, 800 blocks, 4 req/s | 19.6% | 26.7% | 30.9% | 36.2% |

- Belady, which knows the future, sits about 15 points above LRU in most scenarios, so there
  is room even with stable popularity: what matters is how soon content comes back, not whether.
- Share of the LRU-to-Belady gap closed (mean / worst scenario): decayed frequency with a 20-60 s
  half-life 0.54-0.55 / 0.31-0.36, LFU 0.55 / 0.22, segmented LRU 0.36 / 0.17, S3-FIFO 0.26 / 0.15
  (`results/tables/phase5/sweep.txt`). Every policy beats LRU in every scenario.
- Ghost lists (segmented LRU + ghost, S3-FIFO) do not help: about 96% of evicted content comes
  back in our traces, so "came back once" does not single out popular content.
- Slow decay loses when popularity changes often: on the drift-every-60-s trace LFU closes 22% of
  the gap, a 20-30 s half-life 35-36%. A 5-10 s half-life forgets before content returns.
- Choice: decayed frequency with a 30 s half-life (best mean, near-best worst case; 30 s is about
  the 90th percentile of the reuse gap measured in Phase 4). It gains 4.8 to 11.3 points of hit
  rate over LRU. This is the classic LRFU policy (Lee et al., 2001), applied to vLLM's prefix
  cache with a count of every block a request asks for, hit or not. Segmented LRU (75%
  protected) is kept as the simpler comparison policy; both go into vLLM in Phase 6,
  selected with `KV_EVICT_POLICY`.
- Limits: the timeline is fixed, so these are hit rates, not goodput (Phases 6 and 7 measure
  that on the GPU). Our traces draw documents from a Zipf distribution with stable popularity,
  which favours frequency; published studies of multi-turn session traces find frequency
  policies weak, so the drift traces are our guardrail and the claim is limited to
  retrieval-style workloads. Parameters were tuned on dev traces only; Phase 7 uses test seeds.


#### Phase 5.4: where the remaining gap comes from
To see whether a better algorithm could close more of the gap, each admission in the logs was
matched to the request the client sent (FCFS order, checked by prompt length; all 12 logs match,
[`sim/align.py`](../sim/align.py)). This gives arrival times, so the simulator knows which requests
were waiting at any moment and which popularity phase was active.

![Value of knowing requests in advance](../results/figures/phase5/sim_lookahead.png)

| Share of the LRU-to-Belady gap closed (12 logs) | mean | worst |
|---|---|---|
| decayed frequency, 30 s (chosen) | 0.55 | 0.35 |
| + protect blocks needed by requests already waiting | 0.56 | 0.36 |
| oracle: true popularity of every prefix, no timing | 0.64 | 0.47 |
| oracle: every admission known 0.5 / 1 / 2 / 5 s ahead | 0.63 / 0.69 / 0.78 / 0.88 | 0.47 / 0.55 / 0.71 / 0.84 |
| application hints, 0.5 s ahead, 5 candidate documents | 0.61 | 0.45 |
| same, only half of the requests send hints | 0.58 | 0.40 |

- Estimating popularity better can close at most 9% more of the gap (decayed frequency to the
  popularity oracle; up to 3.7 points on the drift-every-60-s trace, under 2 elsewhere). Two
  attempts at adapting faster to popularity changes (two half-lives, a global "forget" when
  demand shifts) did not beat the single 30 s half-life on synthetic traces: the short window is
  too noisy, and the shift signal too weak when the same documents only change rank.
- The other 36% is timing: knowing which requests come next. vLLM already knows the requests in
  its waiting queue, but at these operating points they are admitted after 10-50 ms (p99 up to
  0.55 s), which is worth 0.1 points. Knowing admissions 1 s ahead would beat perfect popularity
  knowledge; 5 s ahead would close 88% of the gap.
- In a simple retrieval-augmented application the prompt is sent as soon as the documents are
  known, so there is no lead time. A pipeline with reranking knows a shortlist of candidates a
  few hundred milliseconds before the final prompt. Simulated as hints 0.5 s ahead naming 5
  candidates (one of them used), they add 0.2 to 1.7 points over decayed frequency (about 0.9 on
  average) and never make a scenario worse; with half of the requests sending hints the gain
  halves.
- Decision: the main line is decayed frequency (plus the free waiting-queue protection), which
  needs no help from the application. Application hints are an optional extension for Phase 6
  if time allows; similar advance-knowledge ideas exist for agent workflows (KVFlow,
  Continuum), where lead times are longer.

### Phase 6: the policies in vLLM
The eviction order of vLLM's free blocks is now a plug-in (`vllm/v1/core/evict_policy.py` in the
fork, 750 lines; 625 lines of tests). Without `KV_EVICT_POLICY` vLLM runs its own code unchanged. Each
plug-in is a line-by-line port of the simulator policy of the same name, and receives the events
the simulator sees: a hit, a block reused, a block registered, a request arriving, admitted and
released. Dev traces, 1600 blocks, one run per point.

Our method, as implemented (`KV_EVICT_POLICY=df`):
- **Decayed frequency** (LRFU): each prompt block a request could hit adds 1 to the count of its
  hash, hit or not; counts halve every 30 s and survive the block's eviction. The free block with
  the lowest count goes first.
- **Waiting-queue protection**: from arrival until admission, the blocks a waiting request will
  need are evicted only after all others.
- **Children never outrank their parents**: a hash first counted when it is registered (decode
  blocks) starts from its parent's time. Without this, a preempted request's decode block could
  outlive the block before it and become unreachable (found by vLLM's own preemption test); the
  rule changes hit rates by at most 0.1 points on 16 logs but removes that case.

Correctness:
- **Block by block**: every GPU run with the event log on (26 runs, four policies, up to
  overload with preemptions) was replayed in the simulator with the run's own policy, and every
  admission got the same hits ([`sim/parity.py`](../sim/parity.py)). The same holds on CPU for random
  workloads with chunked prefill and preemption ([`sim/vllm_parity.py`](../sim/vllm_parity.py)).
  Making this exact needed log v2 (arrivals, admissions, releases), registering prompt blocks in
  vLLM's order (it matters for S3-FIFO's ghost list), and, for a request preempted in the middle
  of a chunked prefill, taking the missing hashes from its other lives.
- **vLLM's tests**: after every step, no prefix-caching, KV-utility or scheduler test that passed
  before fails (last run: 680 passed, the same 3 environment failures as before any change).
  With a non-LRU policy selected, the extra failures are tests that read LRU's internal linked
  list (6) or assert LRU's eviction order (1); 4 preemption tests that failed with our first
  version led to the "children never outrank their parents" rule.
- **Answers**: SQuAD accuracy is 81.5-82% with every policy (82% with caching off). One request
  at a time, LRU and ours produce identical outputs; reusing cached KV (with any policy) changes
  the exact 64 tokens of about a third of the requests that hit, against recomputing everything,
  so a policy with more hits matches a caching-off reference token for token slightly less
  often (58-62% under load; `results/tables/phase6/correctness_check.txt`, `final_check.txt`).
- **CPU cost** in the KV cache manager per engine step ([`profiling/policy_overhead.py`](../profiling/policy_overhead.py),
  real 12 req/s trace): LRU 117 us, segmented LRU +8 us, S3-FIFO +16 us, ours +67 us (p99
  1.1 ms), against about 9 ms of CPU slack per step (Phase 3.4): under 1%.

Stable trace, 12 requests/s (below the knee, event log on, Phase 6.3; ours without the inherit
rule, which gives 64.5%, TTFT p50 99.5 ms and TPOT p50 16.2 ms in its own run):

| | LRU | segmented LRU 75% | S3-FIFO | ours |
|---|---|---|---|---|
| token hit rate | 56.4% | 61.1% | 59.5% | 64.5% |
| simulator's prediction from the LRU log | | 60.5% | 59.3% | 63.9% |
| TTFT p50 / p99 (ms) | 110 / 375 | 106 / 389 | 107 / 420 | 101 / 372 |
| TPOT p50 (ms) | 18.2 | 17.1 | 17.4 | 16.4 |

At 12 requests/s about 98% of requests meet the SLO with every policy, so goodput (11.6
requests/s) cannot differ. Each scenario was therefore also run at LRU's "near collapse" rate
from Phase 3.3 (`configs/phase6_compare.yaml`, [`eval/compare_policies.py`](../eval/compare_policies.py)):

![Four policies under load](../results/figures/phase6/compare.png)

| Scenario | hit rate LRU -> ours | goodput LRU -> ours (req/s) | segmented LRU | S3-FIFO |
|---|---|---|---|---|
| stable, 14 req/s | 56.7% -> 62.4% | 12.65 -> 12.77 (+0.9%) | +0.7% | -1.2% |
| drift, 14 req/s | 56.6% -> 61.7% | 12.54 -> 12.76 (+1.8%) | +0.7% | +0.3% |
| 30% one-off, 10 req/s | 31.7% -> 39.3% | 8.94 -> 9.23 (+3.3%) | +2.8% | +1.7% |
| 30% one-off, 12 req/s | 31.7% -> 34.5% | 5.93 -> 6.75 (+13.7%) | +10.6% | -1.1% |
| 800 blocks, stable, 8 req/s | 38.9% -> 45.2% | 6.97 -> 7.09 (+1.7%) | +0.9% | -0.1% |

- Ours has the highest hit rate and goodput in all five scenarios, including drift (the
  guardrail for a frequency-based policy). S3-FIFO is below LRU in three of five.
- The simulator's prediction from the LRU log at the same point is within 0.8 points of every
  measured hit rate: the Phase 5 ranking holds on the GPU.
- At a fixed request rate, a higher hit rate turns into little goodput (+0.9 to +3.3%): goodput cannot
  exceed the offered rate, and near the knee misses come from queueing. The gap opens in
  overload (+13.7%). Phase 7 therefore compares **peak goodput** over a sweep of request rates,
  on held-out test traces with three repetitions.

### Phase 7: held-out experiments
Every run uses traces built from the **test** documents, which no earlier phase used for tuning.
Each condition has three traces (seeds 1-3) as its three repetitions, and all policies run on the
same three traces back to back, so every comparison is paired: the change against LRU is computed
per trace, then averaged. Each scenario is swept over rates from where LRU gets busy to one step
past its collapse (Phase 3.3), and a policy is scored by its **peak goodput**, the best goodput over
the sweep. Event log off. 233 runs, about 25 GPU hours, matrix in
[`scripts/phase7_matrix.py`](../scripts/phase7_matrix.py) (`configs/phase7_{a..e}.yaml`), tables and
figures from [`eval/phase7_report.py`](../eval/phase7_report.py) (`results/tables/phase7/`).

| Part | Runs | Content |
|---|---|---|
| A | 48 | stable, 1600 blocks, 12 / 14 / 15 / 16 req/s, 4 policies x 3 traces |
| B | 48 | 30% one-off, 1600 blocks, 8 / 10 / 11 / 12 req/s |
| C | 72 | 800 blocks: stable 6 / 8 / 9, 30% one-off 4 / 6 / 7 req/s |
| D | 38 | drift once at 150 s (14 req/s); caching off; GPU ablation; SQuAD |
| E | 27 | 30% one-off, 800 blocks, 8 req/s (its peak sat at the top rate); drift every 60 s (14 req/s) with an LFU ablation |

**Peak goodput** (requests/s meeting the SLO; mean ± std over 3 traces; in brackets the paired
change against LRU and on how many traces the policy beats LRU; mean token hit rate over all
rates):

| Scenario | LRU | segmented LRU 75% | S3-FIFO | ours |
|---|---|---|---|---|
| stable, 1600 blocks | 13.16 ± 0.16 (hit 57.4%) | 13.40 (+1.8%, 3/3) | 13.19 (+0.2%, 1/3) | **13.66 (+3.8 ± 0.9%, 3/3)** (hit 62.8%) |
| 30% one-off, 1600 blocks | 9.13 ± 0.25 (31.7%) | 9.35 (+2.4%, 3/3) | 9.25 (+1.3%, 3/3) | **9.51 (+4.1 ± 0.6%, 3/3)** (39.2%) |
| stable, 800 blocks | 7.17 ± 0.09 (39.0%) | 7.24 (+0.9%, 3/3) | 7.16 (-0.2%, 1/3) | **7.35 (+2.6 ± 0.2%, 3/3)** (45.6%) |
| 30% one-off, 800 blocks | 5.94 ± 0.22 (21.1%) | 6.03 (+1.5%, 3/3) | 5.94 (+0.1%, 1/3) | **6.07 (+2.3 ± 0.4%, 3/3)** (28.1%) |

Caching off peaks at about 6.1 requests/s with 1600 blocks and 4.8 with 800: prefix caching alone
roughly doubles capacity, and the eviction policy decides a few percent more.

![Goodput change against LRU, paired by trace](../results/figures/phase7/goodput_change_vs_rate.png)

- **Ours is never worse than LRU.** Over all 17 scenario-rate points x 3 traces (51 paired
  comparisons), ours has the higher goodput in 50 and ties in 1 (800 blocks, one-off, 4 req/s,
  where both meet the SLO for 99.75% of requests). Segmented LRU also beats LRU in all 51, by
  less; S3-FIFO is level with LRU (higher in 40 of 51; -2.7% to +2.6%). The ranking is the one the
  simulator gave in Phase 5 and the dev traces gave in Phase 6.6.
- **The gain grows with load.** At light load every policy meets the SLO for almost every request,
  so a higher hit rate cannot show (0-2%). Near the peak ours gains 2-4%, in overload 6-14% (stable
  16 req/s +8.8%, one-off 12 req/s +14.2%, 800 blocks one-off 8 req/s +8.8%). Absolute goodput
  curves: [`goodput_vs_rate.png`](../results/figures/phase7/goodput_vs_rate.png).
- **Latency**: ours has the lowest TTFT p99 at 16 of the 17 points (stable 14 req/s: 586 ms
  against 710 ms; the exception is the lightest 800-block point, 238 ms against segmented LRU's
  236 ms) and a 0.4-2.7 ms lower TPOT p50 than LRU, because fewer prompt tokens are computed per
  engine step ([`ttft_p99_vs_rate.png`](../results/figures/phase7/ttft_p99_vs_rate.png)).
- **The hit-rate gain shrinks with load** (stable 1600 blocks: +7.6 points at 12 req/s, +3.6 at
  16), while LRU's hit rate stays flat. Our guess, not checked: under load more blocks are held by
  running requests, so the policy chooses among fewer free blocks.

**Guardrails** (popularity changes, where counting past requests can mislead), 1600 blocks,
14 req/s:

| Trace | LRU | segmented LRU 75% | S3-FIFO | ours |
|---|---|---|---|---|
| drift once (all documents re-ranked at 150 s) | 13.09 (57.4%) | 13.37 (60.3%) | 13.16 (58.7%) | **13.49 (+3.0%, 3/3)** (62.7%) |
| drift every 60 s | 12.70 (56.7%) | 12.96 (59.4%) | 12.76 (58.3%) | **12.98 (+2.2%, 3/3)** (60.5%) |

Re-ranking every minute is the hardest case for ours: its hit-rate lead over LRU drops to 3.8
points and it is level with segmented LRU on goodput (+0.2%), but it keeps the highest hit rate
and the lowest TTFT p99 (677 ms against 733-781 ms).

**GPU ablation** (one part of ours changed, same traces; change against ours):

| Point | without queue protection | without decay (LFU) | LRU |
|---|---|---|---|
| stable, 14 req/s | -0.6 ± 0.6% (hit -0.1 points) | -0.5 ± 0.3% (0.0) | -3.4% (-6.0) |
| 30% one-off, 10 req/s | -0.2 ± 0.2% (-0.1) | -0.0 ± 0.4% (+0.1) | -3.5% (-8.3) |
| drift every 60 s, 14 req/s | | -0.8 ± 0.9% (-1.1, lower on 3/3 traces) | -2.2% (-3.8) |

- The gain comes from evicting by frequency. Decay is insurance: with stable popularity it neither
  helps nor hurts; when popularity changes every minute it keeps 1.1 more points of hit rate, as
  the simulator predicted (1.9 points on the same kind of trace), but the goodput difference is
  within the noise of three traces.
- Waiting-queue protection has no measurable effect at these loads: requests wait only 10-50 ms
  before admission, too short for many evictions to hit their blocks (Phase 5.4 measured the wait
  and predicted 0.1 points).

**Answers**: SQuAD accuracy 82.0% with LRU and with ours (the 50 questions of Phases 3.5 and 6.4,
200 requests in a 12 req/s mix; `results/tables/phase7/qa_accuracy.txt`).

**Limits**: one GPU, and models of 3-8B (Phase 7.6 adds three); synthetic retrieval-style traces with Zipf
popularity, which favour frequency (multi-turn chat traces were not tested); three traces per
condition, enough for the paired differences above but not for small effects such as decay's
goodput gain; peak goodput is read off a sweep with 1 request/s steps.

### Phase 7.6: other models
Does the gain carry over to models with a different cost per miss, KV size and speed? LRU
against ours on three more models, with the Phase 7 design: 1600 blocks, test traces, 3 seeds,
both policies on the same traces ([`scripts/xmodel.py`](../scripts/xmodel.py), `configs/xmodel_*`,
`results/tables/xmodel/`). The documents, seeds and block count are the same, so every model
faces the same block access pattern; what differs is the cost of a miss, the KV size per token
and the decode speed. Each model therefore gets its own SLO, by the Phase 3.1 rule (3x the
low-load, caching-off median, TTFT rounded up to 50 ms and TPOT to 5 ms, which gives 300 / 35 ms
for Qwen2.5-3B), and its own rates around where LRU saturates (a sweep on dev traces).

- **Checks first**: with the event log on, LRU and ours replayed block by block in the simulator
  are IDENTICAL on all three models (6/6 runs), and the simulator's prediction of ours' hit rate
  from the LRU log is within 0.1 points of the measured one. Phi-4-mini and Qwen2.5-7B declare a
  `sliding_window` far above our 4096-token context; vLLM treats them as full attention.

| Model | KV per token | Weights | SLO TTFT / TPOT | Scenario | Peak goodput LRU -> ours (req/s) | Change (traces ahead) | Token hit rate LRU -> ours | SQuAD LRU / ours |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B (Phase 7) | 36 KB | 6.2 GB | 300 / 35 ms | stable | 13.16 -> 13.66 | +3.8 ± 0.9% (3/3) | 57.4% -> 62.8% | 82.0% / 82.0% |
| | | | | 30% one-off | 9.13 -> 9.51 | +4.1 ± 0.6% (3/3) | 31.7% -> 39.2% | |
| Llama-3.2-3B | 112 KB | 6.4 GB | 300 / 35 ms | stable | 12.01 -> 12.81 | +6.7 ± 2.8% (3/3) | 57.4% -> 62.3% | 86.0% / 86.0% |
| | | | | 30% one-off | 8.15 -> 8.58 | +5.3 ± 0.8% (3/3) | 31.6% -> 40.6% | |
| Phi-4-mini (3.8B) | 128 KB | 7.7 GB | 350 / 45 ms | stable | 9.77 -> 10.17 | +4.1 ± 1.8% (3/3) | 58.5% -> 62.3% | 94.0% / 94.0% |
| | | | | 30% one-off | 6.89 -> 7.27 | +5.5 ± 0.4% (3/3) | 32.3% -> 39.8% | |
| Qwen2.5-7B | 56 KB | 15.2 GB | 650 / 75 ms | stable | 6.60 -> 6.80 | +3.0 ± 0.7% (3/3) | 57.7% -> 61.6% | 86.5% / 86.0% |
| | | | | 30% one-off | 4.49 -> 4.68 | +4.1 ± 1.1% (3/3) | 31.5% -> 38.6% | |

Rates: Llama stable 12 / 14 / 16, one-off 8 / 9 / 10; Phi-4-mini 10 / 11 / 12 and 6 / 7 / 8 / 9
(9 added because the peak sat at 8); Qwen2.5-7B 7 / 8 / 9 and 4 / 5 / 6 req/s. Every peak lies
inside its sweep (where it is at the lowest rate, a lower rate cannot give more goodput than its
own rate).

- **The gain carries over**: on all four models and both scenarios ours raises peak goodput by
  3.0-6.7%, on every trace; the hit-rate gain (4-9 points) is about the same on every model.
- **The same pattern with load**: the gap widens in overload, e.g. Llama stable 16 req/s 7.83 ->
  9.47 req/s, Phi-4-mini one-off 9 req/s 4.53 -> 5.40, Qwen2.5-7B stable 9 req/s 2.75 -> 3.69.
- The gains are somewhat larger on the two models with the largest KV per token (Llama, Phi),
  where decoding many requests is most expensive, but four models are too few to call it a trend.
- **Answers**: within each model LRU and ours score the same or one request apart. Absolute
  accuracy is not comparable across models (raw completion without chat template).

## Repository layout
| Path | Content | Phase |
|---|---|---|
| `scripts/` | server launch script, prefix-cache smoke test; Phase 7 run matrix; other models | 1, 7 |
| `workload/` | document pool, question templates, trace generator (dev and test splits) | 2, 7 |
| `client/` | replay client, metrics, timeline plot, experiment runner, W&B uploader | 2 |
| `configs/` | experiment configs (YAML) | 2+ |
| `profiling/` | profiling scripts and results ([README](../profiling/README.md)); CPU cost of the policies | 3, 6 |
| `docs/` | notes for the team (how vLLM evicts prefix-cache blocks) | 4 |
| `eventlog/` | block event log analysis and overhead check ([README](../eventlog/README.md)) | 4 |
| `eval/` | correctness and quality checks; policy comparison; Phase 7 tables and figures | 3, 6, 7 |
| `demo/` | dashboard that replays recorded runs side by side, one self-contained HTML page ([README](../demo/README.md)) | 8 |
| `sim/` | offline eviction simulator, policies, sweep and figures; replay checks against vLLM ([README](../sim/README.md)) | 5, 6 |
| `results/` | summary tables and figures (raw runs are not in git) | 3+ |
| `third_party/vllm/` | our vLLM fork (submodule, branch `prefix-evict` from v0.33.0), installed editable | 4, 6 |

## W&B
See section 7 of the [README](../README.md).
