# Cross-model: peak goodput, LRU against ours (1600 blocks, test traces, 3 seeds, paired)

| model | KV per token (KB) | weights (GB) | SLO TTFT / TPOT (ms) | scenario | peak goodput LRU -> ours (req/s) | change (traces ahead) | token hit rate LRU -> ours | SQuAD LRU / ours |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B (Phase 7) | 36 | 6.2 | 300 / 35 | stable | 13.16 -> 13.66 | +3.8 ± 0.9% (3/3) | 0.574 -> 0.628 | 82.0% / 82.0% |
| | | | | 30% one-off | 9.13 -> 9.51 | +4.1 ± 0.6% (3/3) | 0.317 -> 0.392 |  |
| Llama-3.2-3B | 112 | 6.43 | 300 / 35 | stable | 12.01 -> 12.81 | +6.7 ± 2.8% (3/3) | 0.574 -> 0.623 | 86.0% / 86.0% |
| | | | | 30% one-off | 8.15 -> 8.58 | +5.3 ± 0.8% (3/3) | 0.316 -> 0.406 |  |
| Phi-4-mini (3.8B) | 128 | 7.67 | 350 / 45 | stable | 9.77 -> 10.17 | +4.1 ± 1.8% (3/3) | 0.585 -> 0.623 | 94.0% / 94.0% |
| | | | | 30% one-off | 6.89 -> 7.27 | +5.5 ± 0.4% (3/3) | 0.323 -> 0.398 |  |
| Qwen2.5-7B | 56 | 15.23 | 650 / 75 | stable | 6.60 -> 6.80 | +3.0 ± 0.7% (3/3) | 0.577 -> 0.616 | 86.5% / 86.0% |
| | | | | 30% one-off | 4.49 -> 4.68 | +4.1 ± 1.1% (3/3) | 0.315 -> 0.386 |  |
