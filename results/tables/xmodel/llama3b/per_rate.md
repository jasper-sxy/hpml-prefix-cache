# Phase 7: every operating point (mean ± std over trace seeds)

## stable, 1600 blocks

| rate | metric | LRU | ours |
|---|---|---|---|
| 12 | goodput (req/s) | 11.68 ± 0.14 | 11.98 ± 0.14 |
| 12 | SLO met | 0.955 ± 0.014 | 0.980 ± 0.009 |
| 12 | token hit rate | 0.572 ± 0.001 | 0.643 ± 0.009 |
| 12 | TTFT p99 (ms) | 556 ± 148 | 396 ± 116 |
| 14 | goodput (req/s) | 12.01 ± 0.16 | 12.81 ± 0.37 |
| 14 | SLO met | 0.848 ± 0.017 | 0.904 ± 0.031 |
| 14 | token hit rate | 0.575 ± 0.003 | 0.623 ± 0.006 |
| 14 | TTFT p99 (ms) | 986 ± 166 | 904 ± 162 |
| 16 | goodput (req/s) | 7.83 ± 0.81 | 9.47 ± 0.89 |
| 16 | SLO met | 0.484 ± 0.052 | 0.585 ± 0.059 |
| 16 | token hit rate | 0.576 ± 0.005 | 0.603 ± 0.005 |
| 16 | TTFT p99 (ms) | 2463 ± 988 | 2038 ± 886 |

## 30% one-off, 1600 blocks

| rate | metric | LRU | ours |
|---|---|---|---|
| 8 | goodput (req/s) | 7.68 ± 0.14 | 7.84 ± 0.12 |
| 8 | SLO met | 0.965 ± 0.005 | 0.985 ± 0.001 |
| 8 | token hit rate | 0.315 ± 0.018 | 0.425 ± 0.017 |
| 8 | TTFT p99 (ms) | 382 ± 4 | 322 ± 11 |
| 9 | goodput (req/s) | 8.15 ± 0.20 | 8.56 ± 0.23 |
| 9 | SLO met | 0.904 ± 0.028 | 0.949 ± 0.032 |
| 9 | token hit rate | 0.316 ± 0.018 | 0.407 ± 0.022 |
| 9 | TTFT p99 (ms) | 662 ± 79 | 514 ± 68 |
| 10 | goodput (req/s) | 7.55 ± 0.36 | 8.43 ± 0.41 |
| 10 | SLO met | 0.752 ± 0.036 | 0.840 ± 0.043 |
| 10 | token hit rate | 0.317 ± 0.019 | 0.385 ± 0.023 |
| 10 | TTFT p99 (ms) | 1039 ± 73 | 936 ± 57 |
