# Table 3: peak goodput on held-out traces

Per seed, the best goodput over the swept rates; mean ± std over the 3 seeds. Change against LRU is computed per seed, then averaged. Hit rate: mean over all rates and seeds.

| scenario | LRU | segmented LRU 75% | S3-FIFO | ours |
|---|---|---|---|---|
| stable, 1600 blocks | 12.01 ± 0.16; hit 0.574 | - | - | 12.81 ± 0.37 (+6.7 ± 2.8%, ahead on 3/3 traces); hit 0.623 |
| 30% one-off, 1600 blocks | 8.15 ± 0.20; hit 0.316 | - | - | 8.58 ± 0.27 (+5.3 ± 0.8%, ahead on 3/3 traces); hit 0.406 |
