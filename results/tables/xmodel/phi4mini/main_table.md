# Table 3: peak goodput on held-out traces

Per seed, the best goodput over the swept rates; mean ± std over the 3 seeds. Change against LRU is computed per seed, then averaged. Hit rate: mean over all rates and seeds.

| scenario | LRU | segmented LRU 75% | S3-FIFO | ours |
|---|---|---|---|---|
| stable, 1600 blocks | 9.77 ± 0.16; hit 0.585 | - | - | 10.17 ± 0.26 (+4.1 ± 1.8%, ahead on 3/3 traces); hit 0.623 |
| 30% one-off, 1600 blocks | 6.89 ± 0.16; hit 0.323 | - | - | 7.27 ± 0.17 (+5.5 ± 0.4%, ahead on 3/3 traces); hit 0.398 |
