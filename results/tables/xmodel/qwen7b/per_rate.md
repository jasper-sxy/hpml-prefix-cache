# Phase 7: every operating point (mean ± std over trace seeds)

## stable, 1600 blocks

| rate | metric | LRU | ours |
|---|---|---|---|
| 7 | goodput (req/s) | 6.60 ± 0.20 | 6.78 ± 0.14 |
| 7 | SLO met | 0.940 ± 0.028 | 0.964 ± 0.023 |
| 7 | token hit rate | 0.575 ± 0.005 | 0.635 ± 0.007 |
| 7 | TTFT p99 (ms) | 1391 ± 478 | 1121 ± 522 |
| 8 | goodput (req/s) | 6.08 ± 0.48 | 6.69 ± 0.28 |
| 8 | SLO met | 0.757 ± 0.059 | 0.832 ± 0.037 |
| 8 | token hit rate | 0.576 ± 0.000 | 0.612 ± 0.004 |
| 8 | TTFT p99 (ms) | 2226 ± 484 | 2022 ± 480 |
| 9 | goodput (req/s) | 2.75 ± 0.69 | 3.69 ± 0.86 |
| 9 | SLO met | 0.307 ± 0.078 | 0.408 ± 0.100 |
| 9 | token hit rate | 0.578 ± 0.002 | 0.601 ± 0.003 |
| 9 | TTFT p99 (ms) | 6057 ± 2308 | 4156 ± 689 |

## 30% one-off, 1600 blocks

| rate | metric | LRU | ours |
|---|---|---|---|
| 4 | goodput (req/s) | 3.91 ± 0.11 | 3.95 ± 0.11 |
| 4 | SLO met | 0.978 ± 0.005 | 0.988 ± 0.002 |
| 4 | token hit rate | 0.307 ± 0.018 | 0.412 ± 0.010 |
| 4 | TTFT p99 (ms) | 847 ± 140 | 675 ± 31 |
| 5 | goodput (req/s) | 4.49 ± 0.05 | 4.68 ± 0.05 |
| 5 | SLO met | 0.893 ± 0.017 | 0.930 ± 0.015 |
| 5 | token hit rate | 0.319 ± 0.016 | 0.393 ± 0.012 |
| 5 | TTFT p99 (ms) | 1729 ± 209 | 1515 ± 217 |
| 6 | goodput (req/s) | 2.99 ± 0.32 | 3.43 ± 0.30 |
| 6 | SLO met | 0.501 ± 0.053 | 0.574 ± 0.050 |
| 6 | token hit rate | 0.318 ± 0.020 | 0.353 ± 0.018 |
| 6 | TTFT p99 (ms) | 4394 ± 782 | 4028 ± 464 |
