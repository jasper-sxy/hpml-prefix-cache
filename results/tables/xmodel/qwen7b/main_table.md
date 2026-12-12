# Table 3: peak goodput on held-out traces

Per seed, the best goodput over the swept rates; mean ± std over the 3 seeds. Change against LRU is computed per seed, then averaged. Hit rate: mean over all rates and seeds.

| scenario | LRU | segmented LRU 75% | S3-FIFO | ours |
|---|---|---|---|---|
| stable, 1600 blocks | 6.60 ± 0.20; hit 0.577 | - | - | 6.80 ± 0.18 (+3.0 ± 0.7%, ahead on 3/3 traces); hit 0.616 |
| 30% one-off, 1600 blocks | 4.49 ± 0.05; hit 0.315 | - | - | 4.68 ± 0.05 (+4.1 ± 1.1%, ahead on 3/3 traces); hit 0.386 |
