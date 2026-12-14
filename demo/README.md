# demo/  (Phase 8)

A dashboard that replays recorded GPU runs of the same trace under different configurations
side by side. It is one self-contained HTML file (`demo.html`, about 0.5 MB, no network access
needed): open it in a browser. It shows only what the runs recorded; nothing is simulated.

| File | Content |
|---|---|
| `build_demo.py` | recorded runs + the committed result tables -> `demo.html` |
| `template.html` | the page (plain HTML, CSS and JavaScript, no libraries) |
| `test_build_demo.py` | tests on small synthetic runs |
| `demo.html` | the page built from the 18 burst and drift runs of `results/supplement/burst_drift/` (added by PR #1) |

## What the page shows

- **Controls**: scenario, trace (seed), play / pause, speed, and a time slider. The page opens at
  the end of the run; Play restarts from 0 s.
- **Tiles**: goodput, share of requests meeting the SLO, token hit rate and TTFT p99 for each
  configuration, from the start of the run to the playhead, with ours against LRU. At the end
  of the run they equal the run's `summary.json`.
- **Four charts over time** (trailing 10 s): token hit rate, TTFT p99 with the SLO line, share
  of requests missing the SLO, and requests in flight. The drift or burst is marked.
- **Document map**: one row per document (most requested on top), one column per 10 s; the
  colour is the share of that document's prompt tokens read from the cache. Below it, the token
  hit rate of the top 10, 11-20, 21-40 and 41-80 documents and of the one-off documents.
- **Peak goodput on held-out traces**: ours against LRU for the four models and both scenarios
  (Phases 7 and 7.6), read from `results/tables/`, and the caching-off peak for scale.

Every chart has a hover readout and a table view.

## Build

    python -m pytest -q demo/test_build_demo.py
    python demo/build_demo.py results/supplement/burst_drift/measurements        # the bundles of PR #1
    python demo/build_demo.py results/raw/phase8_guardrails -o demo/demo.html     # run directories

Inputs can be run directories (`results/raw/<exp>/<run>/`), whole experiment folders, or the
`.json.gz` bundles; they can be mixed. Runs are grouped by trace: same model, KV budget,
scenario and rate form one scenario in the menu, each seed is one trace, and every
configuration found for that trace becomes one series (caching off, LRU, segmented LRU, S3-FIFO,
ours and its two ablations). Needs numpy; about one second for 18 runs.

From run directories that contain `timeseries.jsonl`, the fourth chart shows the KV blocks in
use by running requests (vLLM's `kv_cache_usage_perc` times the block count; the rest of the
budget is free or cached for reuse). The bundles do not carry these samples, so the page built
from them shows requests in flight instead.

## Checks

- End-of-run tiles against each run's own `summary.json`, all 18 runs: goodput within 0.001
  req/s, SLO attainment and token hit rate within 0.0001, TTFT p99 within 0.1 ms (rounding).
  `test_build_demo.py` repeats this against `client/metrics.py` on a synthetic run.
- The page was opened in headless Chromium in light and dark mode (no console errors); play,
  the slider, both menus and the hover readouts were exercised.

## A three-minute walk-through

1. **Drift, 12 req/s, at 300 s.** Read the tiles: on the same trace ours serves 63.8% of prompt
   tokens from the cache against 57.3%, and TTFT p99 is 314 ms against 403 ms (trace 1).
2. **Play at 16x.** The hit-rate lines separate within the first 30 s. At 150 s the popularity
   ranking changes: both lines dip, and in the document map the dark rows move to other
   documents under both policies within a few columns.
3. **Document map and bars.** Ours keeps the most requested documents cached almost all the time
   (top 10: 94% against 84%).
4. **Burst, 12 req/s.** Twenty one-off documents arrive at 150 s; TTFT p99 passes 1.5 s under
   both policies and recovers within about 20 s. The bars show the price of our policy: the
   least requested documents (41-80) hit less often than under LRU (10% against 15%).
5. **Last section.** The gain in peak goodput on held-out traces, 2.3-6.7% on four models.

## Limits

- The recorded runs available outside the GPU server compare LRU and ours only. A caching-off run at these rates is far past its
  peak (about 6.1 req/s), so its latency would dwarf the other series in the same chart; the
  page reports caching off in the last section instead.
- Example outputs are not shown: generated token IDs stay in `results/raw/` on the server.
- The bundles hold 12 req/s and 10 req/s runs, below LRU's collapse, so goodput differs by
  0.6-1.7%; the gain in peak goodput is in the last section.
