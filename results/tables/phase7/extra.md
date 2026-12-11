# Phase 7: guardrail, reference and ablation

## Drift (popularity re-ranked once at 150 s, or every 60 s), 14 req/s, 1600 blocks

| scenario | rate | policy | goodput | SLO met | TTFT p99 |
|---|---|---|---|---|---|
| drift once (150 s), 1600 blocks | 14 | LRU | 13.09 ± 0.14 | 0.924 ± 0.015 | 716 ± 124 |
| drift once (150 s), 1600 blocks | 14 | segmented LRU 75% | 13.37 ± 0.17 | 0.943 ± 0.019 | 648 ± 117 |
| drift once (150 s), 1600 blocks | 14 | S3-FIFO | 13.16 ± 0.20 | 0.928 ± 0.019 | 703 ± 124 |
| drift once (150 s), 1600 blocks | 14 | ours | 13.49 ± 0.15 | 0.952 ± 0.018 | 613 ± 133 |
| drift every 60 s, 1600 blocks | 14 | LRU | 12.70 ± 0.10 | 0.898 ± 0.006 | 763 ± 88 |
| drift every 60 s, 1600 blocks | 14 | segmented LRU 75% | 12.96 ± 0.14 | 0.916 ± 0.009 | 733 ± 89 |
| drift every 60 s, 1600 blocks | 14 | S3-FIFO | 12.76 ± 0.12 | 0.902 ± 0.007 | 781 ± 76 |
| drift every 60 s, 1600 blocks | 14 | ours | 12.98 ± 0.14 | 0.917 ± 0.009 | 677 ± 77 |

## Caching off (stable traces)

| scenario | rate | policy | goodput | SLO met | TTFT p99 |
|---|---|---|---|---|---|
| caching off, 800 blocks | 4 | caching off | 3.97 ± 0.16 | 0.990 ± 0.002 | 302 ± 11 |
| caching off, 800 blocks | 6 | caching off | 4.77 ± 0.14 | 0.787 ± 0.019 | 939 ± 46 |
| caching off, 1600 blocks | 6 | caching off | 5.92 ± 0.10 | 0.979 ± 0.002 | 335 ± 9 |
| caching off, 1600 blocks | 8 | caching off | 6.08 ± 0.24 | 0.754 ± 0.022 | 910 ± 91 |

## GPU ablation of our method (same traces as the main runs)

| point | variant | goodput | change vs ours | token hit rate |
|---|---|---|---|---|
| drift every 60 s, 1600 blocks, 14 req/s | LRU | 12.70 ± 0.10 | -2.2 ± 0.4% | 0.567 ± 0.004 |
| drift every 60 s, 1600 blocks, 14 req/s | ours | 12.98 ± 0.14 |  | 0.605 ± 0.006 |
| drift every 60 s, 1600 blocks, 14 req/s | ours with LFU (no decay) | 12.87 ± 0.11 | -0.8 ± 0.9% | 0.594 ± 0.006 |
| 30% one-off, 1600 blocks, 10 req/s | LRU | 9.13 ± 0.25 | -3.5 ± 0.4% | 0.317 ± 0.019 |
| 30% one-off, 1600 blocks, 10 req/s | ours | 9.46 ± 0.22 |  | 0.400 ± 0.023 |
| 30% one-off, 1600 blocks, 10 req/s | ours without queue protection | 9.44 ± 0.22 | -0.2 ± 0.2% | 0.399 ± 0.024 |
| 30% one-off, 1600 blocks, 10 req/s | ours with LFU (no decay) | 9.45 ± 0.21 | -0.0 ± 0.4% | 0.401 ± 0.021 |
| stable, 1600 blocks, 14 req/s | LRU | 13.11 ± 0.11 | -3.4 ± 0.3% | 0.574 ± 0.004 |
| stable, 1600 blocks, 14 req/s | ours | 13.56 ± 0.14 |  | 0.634 ± 0.008 |
| stable, 1600 blocks, 14 req/s | ours without queue protection | 13.48 ± 0.23 | -0.6 ± 0.6% | 0.633 ± 0.008 |
| stable, 1600 blocks, 14 req/s | ours with LFU (no decay) | 13.50 ± 0.17 | -0.5 ± 0.3% | 0.634 ± 0.008 |
