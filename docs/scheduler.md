# Optional live scheduler timing

Use an isolated, editable test checkout of `jasper-sxy/vllm` at `f13f8570f049052249bf087ec2cee42149544f9f` on a dedicated single-engine Linux GPU machine. Keep this profiling batch separate from the official uninstrumented goodput measurements. The runner stops other `vllm serve` processes. From the project root, with the original Qwen test pool and Phase 7 stable 12 req/s traces available, run the following.

```bash
set -e
git -C third_party/vllm rev-parse HEAD
git -C third_party/vllm apply --check ../../patches/phase8_scheduler.patch
git -C third_party/vllm apply ../../patches/phase8_scheduler.patch
python client/run_experiment.py configs/phase8_scheduler.yaml --dry-run
python client/run_experiment.py configs/phase8_scheduler.yaml
git -C third_party/vllm apply -R --check ../../patches/phase8_scheduler.patch
git -C third_party/vllm apply -R ../../patches/phase8_scheduler.patch
mkdir -p results/tables/phase8
python profiling/scheduler_report.py results/raw/phase8_scheduler > results/tables/phase8/scheduler.json
```

If interrupted after patching, run both reverse commands before further serving. Missing traces can be generated with `python workload/make_trace.py --split test --rate 12 --seed 1` repeated for seeds 2 and 3. The six runs compare LRU and final DF under the same instrumentation on each trace. Allow roughly 39 GPU minutes at 6.5 minutes per run.

The runner sets `KV_SCHED_TIMING_LOG` only for the test servers with `scheduler_timing: true`. Each server opens a fresh `scheduler_timing.tsv` in its own run directory. Rows contain call number, scheduled tokens, thread CPU ns and elapsed ns. Clock reads surround the body of `Scheduler.schedule`. File writes occur afterwards and can perturb the next step. Both policies incur the clock and logging overhead.

The report counts all completed calls and computes mean, median and p99 in µs for calls with positive scheduled tokens. It pairs DF minus LRU within each seed and reports mean and sample SD over three deltas. Inspect both clocks and active-call counts. Thread CPU measures the calling thread, while wall time includes stalls. These timings exclude engine work outside schedule, other threads, model execution and request handling. They cannot establish full engine CPU use.

Run `python -m unittest profiling.test_scheduler_report -v` for offline checks. The patch and synthetic tests supply no live results.
