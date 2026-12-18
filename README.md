# HPML Final Project: Workload-Aware Prefix KV-Cache Management

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

---

## Team Information

- **Team ID:** 41
- **Members:**
  - Charlotte Chen (hc3558, GitHub: [@CharlotteChen2002](https://github.com/CharlotteChen2002)): GPU and server performance profiling
  - Mingyuan Zheng (mz3143, GitHub: [@myzzz29](https://github.com/myzzz29)): KV-cache block tracing, eviction policies in the simulator and in vLLM, supplementary GPU experiments
  - Xuanyi Shen (xx2530, GitHub: [@jasper-sxy](https://github.com/jasper-sxy)): model deployment and serving integration, workload and replay pipeline, experiment runner
  - Zhixiang Luan (zl3806, GitHub: [@lzxgetoffearly-a11y](https://github.com/lzxgetoffearly-a11y)): load experiments, policy comparison under load, held-out evaluation, Mooncake trace replay
  - Thomas Duan (hd2593, GitHub: [@hd2593](https://github.com/hd2593)): correctness and answer-quality checks, cross-model evaluation, replay dashboard

### Contribution Statements

- **Charlotte Chen:** I built the measurement side of each run: sampling vLLM's `/metrics` and GPU utilization and memory once per second during replay (`client/replay.py`), and the per-run timeline plot (`client/plot_run.py`). I profiled the baseline server: the request-time breakdown from vLLM's metrics (`profiling/server_breakdown.py`, `profiling/iteration_log.py`), the Nsight Systems capture and per-step GPU time analysis (`profiling/nsys_capture.sh`, `profiling/nsys_steps.py`), and `profiling/README.md`. I led the profiling step of the project.

- **Mingyuan Zheng:** I traced how vLLM allocates and frees prefix blocks and added an opt-in block event log (`docs/vllm_eviction_notes.md`, `eventlog/`), then used these logs to compare eviction policies in the offline simulator (`sim/policies.py`, `sim/sweep.py`). I implemented the chosen policies in our vLLM fork and verified them block by block against the simulator (`third_party/vllm`, `sim/parity.py`). I also ran the supplementary burst/drift, serial-reference and scheduler-timing experiments (`results/supplement/`).

- **Xuanyi Shen:** I set up vLLM 0.33.0 with our fork as a submodule, the server launch script and the prefix-cache smoke test (`scripts/`), and set the latency SLOs from caching-off calibration runs. I built the workload and replay pipeline: the WikiText-103 document pool, question templates, trace generator, replay client, metrics, the one-click experiment runner and the W&B uploader (`workload/`, `client/`). I wrote the core of the offline simulator that replays vLLM's event log (`sim/simulate.py`), and deployed the three additional models for the cross-model study (`scripts/xmodel.py`).

- **Zhixiang Luan:** I added continuous one-off traffic to the workload (`workload/make_trace.py`, `workload/build_doc_pool.py`) and ran the LRU load sweeps over KV budgets, scenarios, popularity skew and prefix length (`client/plot_sweep.py`). I ran the four-policy comparison under load (`eval/compare_policies.py`), and built and ran the held-out evaluation on the test traces and its report (`scripts/phase7_matrix.py`, `eval/phase7_report.py`). I also replayed the Mooncake production traces in the simulator (`realtrace/`).

- **Thomas Duan:** I built the correctness and answer-quality checks: output agreement against a caching-off reference and SQuAD accuracy (`eval/compare_outputs.py`, `eval/build_qa_set.py`, `eval/score_qa.py`). For our method, I ran vLLM's test suite under every policy, measured the CPU cost of each policy (`profiling/policy_overhead.py`), and checked output agreement and answer accuracy. I ran the cross-model experiments on Llama-3.2-3B, Phi-4-mini and Qwen2.5-7B, including the fix that scores answers only up to the model's end token (`scripts/xmodel.py`). I also built the dashboard that replays recorded runs side by side (`demo/`).


## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | https://github.com/jasper-sxy/hpml-prefix-cache |
| Experiment-tracking dashboard (public) | https://forge.coreweave.com/wandb/jasper_s-columbia-university/hpml-prefix-cache-final |
| Final report | [`deliverables/Team41_HPML_Final_Report.pdf`](deliverables/) |
| Final presentation | [`deliverables/Team41_HPML_Final_Presentation.pptx`](deliverables/) |

The report and presentation in `deliverables/` are the same files uploaded to CourseWorks.

*Note on commit history:* We worked on one shared GPU server, and all commits were pushed from Xuanyi's account. We set the author of each commit to the member who did the work, following the division of labor above.

---

## 1. Problem Statement

We target LLM **inference** with vLLM's prefix caching, for retrieval-style workloads where many requests share a long document prefix, so each cache miss repeats about 64 ms of prefill on the GPU. Under a fixed KV-cache budget, vLLM evicts cached prefixes in least-recently-used (LRU) order, which decides how many later requests can still reuse them. Our bottleneck is **KV-cache memory capacity**: prefill and decode already run at 80-90% of the GPU's limits, so the remaining gain is to evict fewer prefixes that are needed again. We ask whether a workload-aware eviction policy raises goodput over LRU, including when prefix popularity shifts.

---

## 2. Model and Setup

- **Model:** Qwen2.5-3B-Instruct (3B, BF16). Cross-model validation: Llama-3.2-3B-Instruct, Phi-4-mini-instruct (3.8B) and Qwen2.5-7B-Instruct.
- **Framework:** vLLM 0.33.0 (our fork), PyTorch 2.14.0, Python 3.12.
- **Dataset:**
  - [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext) (CC BY-SA 3.0): 4,200 documents of 2,048 tokens, used as shared prompt prefixes.
  - Synthetic request traces built from these documents (Zipf popularity, Poisson arrivals, 300 s each), see [`workload/`](workload/README.md).
  - [SQuAD v1.1](https://huggingface.co/datasets/rajpurkar/squad) (CC BY-SA 4.0): 50 questions for the answer-quality check.
  - [Mooncake FAST'25 traces](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release/traces) (Apache-2.0): three production traces, replayed in the simulator only.
- **Changes from the upstream implementation:** our fork [`jasper-sxy/vllm`](https://github.com/jasper-sxy/vllm) (submodule `third_party/vllm`) makes the eviction order of vLLM's prefix cache pluggable, selected with `KV_EVICT_POLICY`; without it, vLLM is unchanged. Policies: `lru` (vLLM's default), `df` (ours: decayed frequency with waiting-queue protection), and two comparison policies, `slru` (segmented LRU) and `s3fifo` (S3-FIFO). The fork also adds an optional block event log.
- **Hardware:** 1x NVIDIA RTX 4080 SUPER 32 GB, CUDA 13.0, Ubuntu 22.04.

---

## 3. Baseline, Bottleneck and Optimizations

- **Baseline:** vLLM 0.33.0 with its native LRU prefix-cache eviction, serving Qwen2.5-3B-Instruct with a KV budget of 1,600 blocks (25,600 tokens). On the stable test traces, peak goodput is **13.16 ± 0.16 requests/s** at a token hit rate of 57.4% ([source](results/tables/phase7/main_table.md)). Goodput counts the requests per second that meet the SLO (TTFT ≤ 300 ms, TPOT ≤ 35 ms); peak goodput is the best goodput over a sweep of request rates.
- **Bottleneck:** KV-cache memory capacity (see section 1). Profiler evidence ([`profiling/README.md`](profiling/README.md)):
  - Nsight Systems at 12 req/s: the GPU is busy about 98% of the time; prefill kernels reach 80-90% of the BF16 peak and decode kernels about 87% of DRAM bandwidth.
  - Each prefix miss costs about 64 ms of GPU time.
  - Block event log: 94% of missed prompt tokens had been cached earlier and evicted. LRU keeps a freed block for a median of 1.7 s, while its content is requested again after a median of 5.8 s.

| Hypothesis | Optimization | Predicted effect | Measured effect |
| --- | --- | --- | --- |
| LRU remembers a freed block for only about 2 s, but content returns after about 6 s; ordering blocks by how often they are requested should keep popular prefixes through that gap. | **Decayed-frequency eviction:** evict the free block whose prefix has the lowest request count, with counts halving every 30 s. | Token hit rate 56.4% → 64.0% (simulator). | Token hit rate 57.4% → 62.8%; peak goodput +3.8 ± 0.9% (stable) and +4.1 ± 0.6% (30% one-off), ahead of LRU on every test trace. |
| Requests already waiting show which blocks will be hit next, giving 10-50 ms of lookahead. | **Waiting-queue protection:** blocks needed by waiting requests are evicted last. | +0.1 points of hit rate (simulator). | No measurable effect: removing it changes goodput by -0.6 ± 0.6% (stable) and -0.2 ± 0.2% (one-off). |
| Plain request counts mislead when popularity shifts; decay lets old popularity fade. | **Decay** (30 s half-life) instead of plain counts (LFU). | +1.9 points of hit rate when popularity changes every 60 s (simulator). | +1.1 points of hit rate and +0.8 ± 0.9% goodput on the same kind of trace. |

The policy and its 30 s half-life were chosen in the simulator from 14 candidates, on development traces only. Two comparison policies, segmented LRU and S3-FIFO, run on the same plug-in interface.

---

## 4. Results Summary

Qwen2.5-3B-Instruct with 1,600 KV blocks on the stable test traces, mean over 3 test traces; every policy runs on the same traces.

| Metric | Baseline (LRU) | Optimized (ours) | Change | Source |
| --- | --- | --- | --- | --- |
| Task metric: SQuAD accuracy (50 questions) | 82.0% | 82.0% | 0 | [qa_accuracy.txt](results/tables/phase7/qa_accuracy.txt) |
| Latency: TTFT p50 at 14 req/s | 114.9 ms | 106.9 ms | -7.0% | [headline_r14.md](results/tables/phase7/headline_r14.md) |
| Latency: TTFT p99 at 14 req/s | 710 ± 118 ms | 586 ± 127 ms | -17.5% | [per_rate.md](results/tables/phase7/per_rate.md) |
| TPOT p50 at 14 req/s | 21.9 ms | 19.7 ms | -2.3 ms | [headline_r14.md](results/tables/phase7/headline_r14.md) |
| Throughput: peak goodput, stable (req/s) | 13.16 ± 0.16 | 13.66 ± 0.26 | +3.8 ± 0.9% | [main_table.md](results/tables/phase7/main_table.md) |
| Throughput: peak goodput, 30% one-off requests (req/s) | 9.13 ± 0.25 | 9.51 ± 0.31 | +4.1 ± 0.6% | [main_table.md](results/tables/phase7/main_table.md) |
| Goodput at 14 req/s (req/s) | 13.11 ± 0.11 | 13.56 ± 0.14 | +3.4% | [per_rate.md](results/tables/phase7/per_rate.md) |
| Token hit rate at 14 req/s | 57.4% | 63.4% | +6.0 points | [per_rate.md](results/tables/phase7/per_rate.md) |
| Peak GPU memory | 7.6 GiB | 7.6 GiB | 0 (fixed KV budget) | [headline_r14.md](results/tables/phase7/headline_r14.md) |
| CPU time in the KV-cache manager per engine step (offline replay) | 116.8 µs | 183.7 µs | +66.9 µs | [overhead.txt](results/tables/phase6/overhead.txt) |
| Peak goodput on 3 more models | | | +3.0% to +6.7% | [cross_model.md](results/tables/xmodel/cross_model.md) |

Ours has the higher peak goodput on every test trace in all four scenarios (stable and one-off traffic, at 1,600 and 800 blocks; +2.3% to +4.1%). Across 17 scenario-rate points × 3 traces, it has the higher goodput in 50 of 51 paired comparisons and ties in 1.

**Measurement method:**
- **Runs:** 233 GPU runs on Qwen2.5-3B and 153 on the three other models. Each condition is repeated on 3 test traces, and all policies run on the same traces, so changes are paired by trace.
- **Warm-up:** none. Each run starts a fresh vLLM server with an empty prefix cache and replays a 300 s trace open-loop, with temperature 0 and 64 output tokens.
- **Timing:** TTFT and TPOT are measured on the client with a monotonic clock (`time.perf_counter`) from the streamed tokens, so they include queueing. There are no GPU-side timers, so no CUDA synchronization is involved. GPU utilization, GPU memory and vLLM's metrics are sampled once per second.

**Headline result (one sentence):** Replacing vLLM's LRU prefix-cache eviction with decayed frequency raised peak goodput by 3.8% (stable traffic) and 4.1% (with one-off requests) on one RTX 4080 SUPER, on every test trace, with unchanged SQuAD accuracy.

---

## 5. Repository Structure

```
.
├── README.md
├── LICENSE
├── requirements.txt          # pinned versions used for the reported results
├── configs/                  # one YAML per experiment (runs, policy, rate, trace)
├── scripts/                  # server launch, smoke test, held-out evaluation matrix, cross-model driver
├── workload/                 # document pool (WikiText-103), question templates, trace generator
├── client/                   # replay client, metrics, experiment runner, plots, W&B uploaders
├── eval/                     # correctness and SQuAD checks, policy comparison, results report
├── profiling/                # vLLM metrics breakdown, Nsight Systems analysis, policy and scheduler CPU cost
├── eventlog/                 # block event log analysis and overhead check
├── sim/                      # offline eviction simulator, 14 policies, checks against vLLM
├── realtrace/                # Mooncake production traces replayed in the simulator
├── demo/                     # HTML dashboard that replays recorded runs side by side
├── patches/                  # event-log and scheduler-timing patches for the fork
├── docs/                     # vLLM eviction notes, scheduler timing, experiment log
├── results/                  # summary tables and figures, supplementary experiments
├── third_party/vllm/         # our vLLM fork (git submodule)
└── deliverables/             # final report PDF and presentation
```

Raw runs, traces and model weights are not committed; every run used in this README and the report is on the dashboard (section 7).

---

## 6. How to Reproduce

### 6.1 Environment

```bash
git clone --recurse-submodules https://github.com/jasper-sxy/hpml-prefix-cache.git
cd hpml-prefix-cache
conda create -n vllm python=3.12 -y && conda activate vllm
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
pip install vllm==0.33.0                     # official wheel and vLLM's own dependencies
pip install -r requirements.txt

# switch vLLM to our fork (editable), reusing the compiled parts of the official wheel
pip download vllm==0.33.0 --no-deps -d wheels
cd third_party/vllm
SETUPTOOLS_SCM_PRETEND_VERSION=0.33.0 VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_LOCATION=$(ls ../../wheels/vllm-0.33.0-*.whl) \
pip install -e . --no-deps --no-build-isolation
cd ../..
python -c "import vllm.v1.core.evict_policy as p; print(p.__file__)"   # should point into third_party/vllm
```

**Requirements:** Python 3.12, an NVIDIA driver for CUDA 13.0 (580 or newer), and one GPU. Peak GPU memory in our runs: 7.8 GB (Qwen2.5-3B), 9.8 GB (Llama-3.2-3B), 11.4 GB (Phi-4-mini), 17.1 GB (Qwen2.5-7B). Llama-3.2-3B needs an accepted license on Hugging Face (`huggingface-cli login`). If the system `nvcc` is older than CUDA 12.8, keep `VLLM_USE_FLASHINFER_SAMPLER=0` (the runner sets it).

### 6.2 Data

```bash
python workload/build_doc_pool.py --model Qwen/Qwen2.5-3B-Instruct --n-oneoff 4000   # token_digest should be 0274c44d8d4065e1
python scripts/phase7_matrix.py traces       # all test traces used in section 4 (seeds 1-3)
```

The dataset is not committed. `build_doc_pool.py` downloads WikiText-103 from Hugging Face (`Salesforce/wikitext`, license: CC BY-SA 3.0) into `workload/data/`; traces are written to `workload/traces/`. The SQuAD question set is already in `eval/`. For the other three models, run `python scripts/xmodel.py prep <model>` with `llama3b`, `phi4mini` or `qwen7b`.

### 6.3 Baseline and Optimized Runs

```bash
python client/run_experiment.py configs/headline_lru.yaml    # baseline: native LRU, 3 runs
python client/run_experiment.py configs/headline_ours.yaml   # optimized: ours, 3 runs
```

Each config lists its runs and the policy's environment variables. The full held-out evaluation is `configs/phase7_{a..e}.yaml` (233 runs, about 25 GPU hours); the cross-model runs are `configs/xmodel_*_main.yaml`. Each run writes its own folder under `results/raw/`.

### 6.4 Evaluation

```bash
python client/metrics.py results/raw/headline_lru results/raw/headline_ours   # goodput, latency and hit rate per run
python eval/phase7_report.py results/raw/phase7_{a,b,c,d,e}                   # tables and figures of the full held-out evaluation
python eval/score_qa.py --qa eval/qa_squad_n50.json results/raw/phase7_d      # SQuAD accuracy
python sim/parity.py <run_dir>                                                # check an event-log run block by block against the simulator
```

### 6.5 Profiling

```bash
# dev traces used for profiling (seed 0)
for r in 2 6 12 14; do python workload/make_trace.py --rate $r; done
for r in 8 10; do python workload/make_trace.py --rate $r --oneoff-frac 0.3; done
T=workload/traces/Qwen__Qwen2.5-3B-Instruct/L1024_a0.9_r12.0_T300_s0.jsonl

python client/run_experiment.py configs/phase3_profile_b1600.yaml             # runs with vLLM metrics snapshots
python profiling/server_breakdown.py results/raw/phase3_profile_b1600         # request time breakdown
NSYS=/path/to/nsys bash profiling/nsys_capture.sh $T lru_r12                  # Nsight Systems capture during replay
nsys export --type sqlite -o profiling/nsys/lru_r12.sqlite profiling/nsys/lru_r12.nsys-rep
python profiling/nsys_steps.py profiling/nsys/lru_r12.sqlite --plot nsys_steps.png   # GPU time per engine step
python profiling/policy_overhead.py $T --json overhead.json                   # CPU cost of each policy
```

The `.nsys-rep` file opens in Nsight Systems. Live scheduler timing uses a separate patch, see [`docs/scheduler.md`](docs/scheduler.md).

### 6.6 Quickstart: Headline Result

These commands reproduce the 14 req/s rows of section 4 (LRU 13.11 and ours 13.56 req/s goodput, stable trace, 1,600 blocks). After 6.1 they take about 45 minutes on one RTX 4080 SUPER, plus the first download of the model (about 6 GB).

```bash
python workload/build_doc_pool.py --model Qwen/Qwen2.5-3B-Instruct --n-oneoff 4000
for s in 1 2 3; do python workload/make_trace.py --split test --seed $s --rate 14; done
python client/run_experiment.py configs/headline_lru.yaml
python client/run_experiment.py configs/headline_ours.yaml
python client/metrics.py results/raw/headline_lru results/raw/headline_ours
```

The peak-goodput rows need the full rate sweep: `python client/run_experiment.py configs/phase7_a.yaml` (48 runs, about 5 hours), then `python eval/phase7_report.py results/raw/phase7_a`.

**Checkpoints:** not needed. Models are downloaded from Hugging Face, and each run records the model revision in its `experiment.json`.

---

## 7. Experiment Tracking

- **Dashboard:** https://forge.coreweave.com/wandb/jasper_s-columbia-university/hpml-prefix-cache-final (public)
- **Platform:** Weights & Biases
- **Run tags:** baseline runs are tagged `baseline` (native LRU) and optimized runs `optimized` (ours). Other roles: `ablation` (ours without decay or without queue protection), `alt-policy` (segmented LRU, S3-FIFO) and `no-cache` (prefix caching off). Runs are also tagged by model, scenario and KV budget; `phase7` marks the held-out evaluation on Qwen2.5-3B and `phase7.6` the cross-model study.
- **Report or saved view:** [workspace comparing baseline and optimized runs](https://forge.coreweave.com/wandb/jasper_s-columbia-university/hpml-prefix-cache-final?nw=nwuserjasper_s), filtered to one operating point (stable traffic, 1,600 blocks, 14 req/s). Remove the filters to see all 523 runs; the summary run `summary-tables-and-figures` has the comparison across every scenario and request rate.
- **What is logged:**
  - 522 GPU runs, covering every experiment used in this README and the report, each with its full configuration and summary metrics (goodput, throughput in output tokens/s, SLO attainment, latency percentiles, hit rates).
  - Per-second time series of each run (they play the role of training curves): GPU utilization, GPU memory, KV-cache usage, running and waiting requests, preemptions, plus hit rate and TTFT per 15 s window.
  - Sweeps: request-rate sweeps for every policy and scenario, and the simulator's half-life sweep, as tables and figures in the summary run `summary-tables-and-figures`.

---

## 8. Correctness, Trade-offs and Observations

**Correctness or quality check:**
- **Eviction decisions:** every GPU run with the block event log on (32 runs, four policies, including overload with preemptions and three more models) was replayed block by block in the offline simulator with the same policy; every admission got exactly the same hits ([`sim/parity.py`](sim/parity.py)).
- **vLLM's tests:** with the native policy selected, every prefix-caching, KV-utility and scheduler test that passed before our changes still passes (680 passed) ([`results/tables/phase6/`](results/tables/phase6/)).
- **Answer quality** (tolerance: SQuAD accuracy unchanged from LRU on the same trace): 82.0% with LRU and with ours on Qwen2.5-3B; within one request on the other three models ([qa_accuracy.txt](results/tables/phase7/qa_accuracy.txt), [cross_model.md](results/tables/xmodel/cross_model.md)).
- **Output agreement** (tolerance: share of outputs identical to a caching-off, one-request-at-a-time reference no more than 1 point below LRU's): 62.46% with ours against 62.45% with LRU, first 64 tokens of 20,082 requests ([serial reference](results/supplement/serial_reference/README.md)).

**Observations:**

- **Decayed-frequency eviction:** peak goodput +3.8% (stable) and +4.1% (one-off traffic) over LRU, on every test trace, because LRU forgets a freed block after about 2 s while its content returns after about 6 s; counting requests keeps popular prefixes through that gap. The gain grows with load: 0-2% at light load, 2-4% near the peak and 6-14% in overload, where each avoided prefill saves about 64 ms of GPU time.
- **Hit rate vs goodput:** a gain of 5-8 points in hit rate becomes only 2-4% of peak goodput, because below the knee goodput cannot exceed the offered rate, two thirds of hits are on blocks pinned by running requests, which no policy controls, and the hit-rate gain shrinks as load rises.
- **Trade-offs:** about 67 µs more CPU time per engine step inside the KV-cache manager (measured offline on the same request sequence), and a counter per block hash that outlives its block. The policy does not support vLLM's KV offloading to CPU memory, gives nothing at light load, and its advantage over segmented LRU disappears when popularity is re-ranked every minute.
- **What did not work:** waiting-queue protection had no measurable effect, because requests wait only 10-50 ms before admission. Ghost lists did not help, since about 96% of evicted content returns anyway; faster-adapting variants (two half-lives, a reset on demand shifts) did not beat a single 30 s half-life; and S3-FIFO was level with LRU.

![Goodput change against LRU at each request rate, paired by trace](results/figures/phase7/goodput_change_vs_rate.png)

Further material: [experiment log](docs/experiment_log.md), [production traces in the simulator](realtrace/README.md), [supplementary GPU experiments](results/supplement/README.md), [replay dashboard](demo/demo.html).

---

## 9. AI Use Disclosure

> **TODO (team):** check and complete this block; the same block goes in the appendix of the report.

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| Claude | Debugged mismatches between the server environment and our vLLM fork | `scripts/start_server.sh`, `client/run_experiment.py` | Re-ran the prefix-cache smoke test and checked that vLLM loads our fork |
| Claude | Debugged errors when running vLLM with the other three models | `scripts/xmodel.py` | Re-ran each model's check runs and compared them with the simulator |
| Claude | Debugged our SQuAD scoring: answers were read past the model's end token | `eval/score_qa.py` | Re-scored all runs and inspected sample answers and accuracy by hand |
| Claude | Debugged our eviction policy: evicting a prefix's first block left its later blocks unreachable | `vllm/v1/core/evict_policy.py` | Re-ran the simulator and checked GPU runs against it block by block |
| Claude | Documented folder structure and how to run the code | READMEs in folders `client/`, `configs/` ... | Followed the documented commands and checked them against the code |

By submitting, the team confirms that the analysis, interpretations, and conclusions are our own and that all AI assistance is disclosed above.

---

## 10. License and Citation

Released under the MIT License. See [`LICENSE`](LICENSE). The vLLM fork in `third_party/vllm` keeps vLLM's Apache-2.0 license.

```bibtex
@misc{team41_2026hpml,
  title  = {Workload-Aware Prefix KV-Cache Management for Memory-Constrained LLM Inference},
  author = {Shen, Xuanyi and Duan, Thomas and Luan, Zhixiang and Zheng, Mingyuan and Chen, Charlotte},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/jasper-sxy/hpml-prefix-cache}
}
```

**Contact:** open a GitHub Issue or email xx2530@columbia.edu.
