# Headline point: stable trace, 1,600 KV blocks, 14 req/s (Qwen2.5-3B-Instruct)

Per-run values behind the 14 req/s rows of the README results table. Each row is one W&B run
(experiment `phase7_a`); "peak GPU memory" is the maximum of `server/gpu_mem_mib` over the run.

| policy | test trace | goodput (req/s) | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | token hit rate | peak GPU memory (MiB) | W&B run |
|---|---|---|---|---|---|---|---|---|
| LRU | 1 | 13.211 | 113.99 | 668.52 | 22.00 | 0.5774 | 7773 | [pvdrm3m2](https://forge.coreweave.com/wandb/jasper_s-columbia-university/hpml-prefix-cache-final/runs/pvdrm3m2) |
| LRU | 2 | 13.122 | 114.17 | 618.80 | 21.84 | 0.5750 | 7727 | [3izmbglx](https://forge.coreweave.com/wandb/jasper_s-columbia-university/hpml-prefix-cache-final/runs/3izmbglx) |
| LRU | 3 | 12.984 | 116.41 | 843.46 | 21.98 | 0.5705 | 7727 | [gw20uxop](https://forge.coreweave.com/wandb/jasper_s-columbia-university/hpml-prefix-cache-final/runs/gw20uxop) |
| ours | 1 | 13.657 | 107.11 | 579.09 | 19.59 | 0.6351 | 7773 | [xuuivnhk](https://forge.coreweave.com/wandb/jasper_s-columbia-university/hpml-prefix-cache-final/runs/xuuivnhk) |
| ours | 2 | 13.633 | 105.37 | 463.26 | 19.40 | 0.6424 | 7727 | [wlnq3cr1](https://forge.coreweave.com/wandb/jasper_s-columbia-university/hpml-prefix-cache-final/runs/wlnq3cr1) |
| ours | 3 | 13.400 | 108.30 | 717.14 | 20.05 | 0.6257 | 7727 | [j476l1o8](https://forge.coreweave.com/wandb/jasper_s-columbia-university/hpml-prefix-cache-final/runs/j476l1o8) |
| **LRU mean** | | **13.11** | **114.9** | **710** | **21.9** | **0.574** | 7727-7773 | |
| **ours mean** | | **13.56** | **106.9** | **586** | **19.7** | **0.634** | 7727-7773 | |
