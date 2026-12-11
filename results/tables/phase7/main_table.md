# Table 3: peak goodput on held-out traces

Per seed, the best goodput over the swept rates; mean ± std over the 3 seeds. Change against LRU is computed per seed, then averaged. Hit rate: mean over all rates and seeds.

| scenario | LRU | segmented LRU 75% | S3-FIFO | ours |
|---|---|---|---|---|
| stable, 1600 blocks | 13.16 ± 0.16; hit 0.574 | 13.40 ± 0.15 (+1.8 ± 0.1%, ahead on 3/3 traces); hit 0.602 | 13.19 ± 0.24 (+0.2 ± 1.2%, ahead on 1/3 traces); hit 0.589 | 13.66 ± 0.26 (+3.8 ± 0.9%, ahead on 3/3 traces); hit 0.628 |
| 30% one-off, 1600 blocks | 9.13 ± 0.25; hit 0.317 | 9.35 ± 0.25 (+2.4 ± 0.1%, ahead on 3/3 traces); hit 0.361 | 9.25 ± 0.26 (+1.3 ± 0.1%, ahead on 3/3 traces); hit 0.351 | 9.51 ± 0.31 (+4.1 ± 0.6%, ahead on 3/3 traces); hit 0.392 |
| stable, 800 blocks | 7.17 ± 0.09; hit 0.390 | 7.24 ± 0.11 (+0.9 ± 0.2%, ahead on 3/3 traces); hit 0.424 | 7.16 ± 0.13 (-0.2 ± 0.6%, ahead on 1/3 traces); hit 0.410 | 7.35 ± 0.11 (+2.6 ± 0.2%, ahead on 3/3 traces); hit 0.456 |
| 30% one-off, 800 blocks | 5.94 ± 0.22; hit 0.211 | 6.03 ± 0.27 (+1.5 ± 0.8%, ahead on 3/3 traces); hit 0.252 | 5.94 ± 0.24 (+0.1 ± 0.6%, ahead on 1/3 traces); hit 0.238 | 6.07 ± 0.23 (+2.3 ± 0.4%, ahead on 3/3 traces); hit 0.281 |
