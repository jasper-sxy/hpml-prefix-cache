# Supplementary GPU experiments

Qwen2.5-3B-Instruct on RTX 4080 SUPER, with 1,600 KV blocks for the cached comparisons. DF denotes decayed frequency. Each comparison pairs the same trace across policies for three seeds.

| Experiment | Main observation | Evidence |
|---|---|---|
| Burst 10 / 12 and Drift 12 | Mean paired goodput gains of 0.65%, 1.65% and 1.28%. DF won all nine pairs. | [Window summary](burst_drift/tables/summary.csv) |
| Drift 14, existing logs | In the first 10 seconds after the shift, DF gained 1.82 percentage points in hit rate and 0.71 points in SLO attainment. | [Window means](drift14/drift_summary.csv) |
| Serial reference with caching disabled | Across 20,082 requests, 64-token exact match was 62.45% for LRU and 62.46% for DF. The direction varied by workload. | [Comparisons](serial_reference/tables/consistency.csv) |
| Scheduler CPU time, stable 12 req/s | Matching decode batch sizes gave a mean increment of 0.031 ms against an estimated 9 ms budget. The mean across all active steps increased by 0.117 ms. | [Adjusted decode times](scheduler/tables/decode_adjusted.csv) |

Full-run averages can hide short regressions. During the first 10 seconds after Drift 12 shifted, DF missed two more deadlines than LRU. The scheduler estimate concerns average CPU time and does not bound individual steps. Serial agreement measures reproducibility, not answer accuracy. The [direct comparison](drift14/consistency.csv) compares LRU with DF under load, independently of the serial reference.

## Offline checks

Use Python 3.10 or later. Run each command from its linked directory. The scripts read the included measurements and write a new recheck directory. Open the HTML files locally to inspect the charts.

- [Burst and drift](burst_drift/) — `python analyze_runs.py --input measurements --out recheck`
- [Serial reference](serial_reference/) — `python summarize.py --input data --out recheck`
- [Scheduler](scheduler/) — `python analyze.py --input measurements --out recheck`

[Drift 14](drift14/) contains summary tables from historical logs only. For fresh profiling, see the [scheduler instructions](../../docs/scheduler.md). Use uninstrumented runs for goodput comparisons.
