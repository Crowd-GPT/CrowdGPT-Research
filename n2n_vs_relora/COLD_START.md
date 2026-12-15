# ReLoRA from random initialization

The [baseline protocol](README.md) applies throughout. The two new runs use the same random 4M model as dense warm-up for each seed. Rank-32 adapters start on step one, merge after every 384 updates, and restart three times. All vectors train throughout. No adapter targets an embedding.

| Recipe | First stage | Token and position embeddings |
|---|---|---|
| grow | Dense 1M | Train only in stage one |
| relora | Dense 4M | Train only in stage one |
| cold | Adapters and vectors | Frozen at initialization |
| cold_emb | Adapters, vectors and embeddings | Train only in stage one |

The 4096 × 128 token table doubles as the output classifier. The 128 × 128 position table adds 16,384 parameters. Training both adds 540,672 parameters in stage one. This comparison measures their combined effect, including the classifier. It cannot separate their individual contributions.

Run from this directory after preparing the data and baseline records.

    python experiment.py --cold > cold.jsonl
    python sweep.py --cold > cold_batches.jsonl
    python cold_summary.py

Loss is validation cross entropy averaged over seeds 17 and 42. PPL is the exponential of that mean. CBS is the raw gradient noise proxy in tokens, reported separately by seed. Seconds measure the mean training loop time per stage. The sweep reports validation loss reduction on seed 17 at equal token budgets for each batch size. Larger is better in the sweep.

| Recipe | Stage | Trainable | Mean loss | PPL | CBS 17 | CBS 42 | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| grow | 1 | 1,005,056 | 6.2848 | 536.37 | 6447 | 3349 | 3.11 |
| grow | 2 | 992,512 | 6.2382 | 511.91 | 2437 | 2639 | 3.35 |
| grow | 3 | 1,029,248 | 6.2133 | 499.34 | 4897 | 4109 | 3.32 |
| grow | 4 | 1,000,320 | 6.1966 | 491.05 | 2136 | 3072 | 3.40 |
| relora | 1 | 3,998,592 | 6.1624 | 474.56 | 4061 | 2698 | 2.92 |
| relora | 2 | 942,976 | 6.1234 | 456.41 | 3235 | 1863 | 4.84 |
| relora | 3 | 942,976 | 6.0999 | 445.82 | 1954 | 2136 | 4.85 |
| relora | 4 | 942,976 | 6.0822 | 438.01 | 2010 | 2087 | 4.80 |
| cold | 1 | 942,976 | 8.0615 | 3169.93 | 6036 | 4650 | 4.91 |
| cold | 2 | 942,976 | 8.0047 | 2994.98 | 4087 | 7138 | 5.06 |
| cold | 3 | 942,976 | 7.9527 | 2843.10 | 6854 | 6266 | 4.82 |
| cold | 4 | 942,976 | 7.9021 | 2702.95 | 8427 | 8883 | 4.72 |
| cold_emb | 1 | 1,483,648 | 6.1815 | 483.73 | 4111 | 3176 | 4.83 |
| cold_emb | 2 | 942,976 | 6.1297 | 459.29 | 2859 | 1403 | 4.73 |
| cold_emb | 3 | 942,976 | 6.0976 | 444.80 | 2358 | 2146 | 4.84 |
| cold_emb | 4 | 942,976 | 6.0712 | 433.20 | 3025 | 2306 | 4.86 |

## Stage four sweep

| Recipe | 512 | 2048 | 8192 | 16384 |
|---|---:|---:|---:|---:|
| grow | 0.00573 | 0.00434 | 0.00183 | 0.00100 |
| relora | 0.00695 | 0.00493 | 0.00138 | -0.00002 |
| cold | 0.04199 | 0.01474 | 0.00373 | 0.00231 |
| cold_emb | 0.00974 | 0.00764 | 0.00114 | 0.00210 |
