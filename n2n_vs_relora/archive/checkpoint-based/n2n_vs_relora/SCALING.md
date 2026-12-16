# Parallel steps to a common validation improvement

The successful candidate uses synchronous averaging of gradients in a shared rank-8 Fixed-A basis and one global AdamW step. Every worker processes 16 sequences of 128 targets. Node count N gives a global batch of 2048 N. Accumulate sample-weighted gradients, clip the global norm at 1 and update shared B, tied embeddings, position table and all vectors. A stays fixed throughout each run. The LR warms up over four updates to 0.00005 times N raised to the specified LR exponent and stays constant. The LR exponent and the measured speedup exponent are separate quantities.

Each seed starts from its own long-run Fixed-A checkpoint. The same shuffled continuation stream (seed 211) feeds every run. A single GPU emulates synchronous data parallelism by accumulating gradients in chunks of at most 64 sequences. BF16 validation covers 65,536 held-out targets every step through 24 and every fourth step thereafter. First observed crossings have up to three steps of rounding. We use a drop of 0.02 nats from each seed's own initial loss. This exploratory threshold was selected after examining the initial sweep. Speedup is the ratio of mean step counts. Each doubling exponent is log2(previous mean/current mean).

The initial 128-target per worker pilot was stopped after the one-worker run failed to improve over 512 steps. The main comparisons use 2,048 targets per worker. There is no network or straggler model. A real deployment needs a synchronized gradient exchange each step and the reported speedups are in ideal parallel steps only. The earlier local-update experiments use different schedules and are not matched controls.

## LR exponent 0.0

| Nodes | Steps 17 | Steps 42 | Mean steps | Speedup | Doubling exponent | Mean tokens |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 84 | 92 | 88.0 | 1.00 | — | 180,224 |
| 2 | 52 | 56 | 54.0 | 1.63 | 0.705 | 221,184 |
| 4 | 36 | 36 | 36.0 | 2.44 | 0.585 | 294,912 |
| 8 | 24 | 28 | 26.0 | 3.38 | 0.469 | 425,984 |
| 16 | 19 | 20 | 19.5 | 4.51 | 0.415 | 638,976 |
| 32 | 15 | 16 | 15.5 | 5.68 | 0.331 | 1,015,808 |

## LR exponent 0.3

| Nodes | Steps 17 | Steps 42 | Mean steps | Speedup | Doubling exponent | Mean tokens |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 84 | 92 | 88.0 | 1.00 | — | 180,224 |
| 2 | 44 | 48 | 46.0 | 1.91 | 0.936 | 188,416 |
| 4 | 24 | 28 | 26.0 | 3.38 | 0.823 | 212,992 |
| 8 | 15 | 16 | 15.5 | 5.68 | 0.746 | 253,952 |
| 16 | 10 | 10 | 10.0 | 8.80 | 0.632 | 327,680 |
| 32 | 7 | 7 | 7.0 | 12.57 | 0.515 | 458,752 |

## LR exponent 0.5

| Nodes | Steps 17 | Steps 42 | Mean steps | Speedup | Doubling exponent | Mean tokens |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 84 | 92 | 88.0 | 1.00 | — | 180,224 |
| 2 | 40 | 44 | 42.0 | 2.10 | 1.067 | 172,032 |
| 4 | 20 | 21 | 20.5 | 4.29 | 1.035 | 167,936 |
| 8 | 11 | 12 | 11.5 | 7.65 | 0.834 | 188,416 |
| 16 | 7 | 7 | 7.0 | 12.57 | 0.716 | 229,376 |
| 32 | 5 | 5 | 5.0 | 17.60 | 0.485 | 327,680 |

## Square-root LR, target drop 0.06

| Nodes | Steps 17 | Steps 42 | Mean | Speedup | Doubling exponent |
|---|---:|---:|---:|---:|---:|
| 1 | 352 | 384 | 368.0 | 1.00 | — |
| 2 | 160 | 176 | 168.0 | 2.19 | 1.131 |
| 4 | 76 | 88 | 82.0 | 4.49 | 1.035 |
| 8 | 40 | 44 | 42.0 | 8.76 | 0.965 |
| 16 | 22 | 24 | 23.0 | 16.00 | 0.869 |
| 32 | 13 | 14 | 13.5 | 27.26 | 0.769 |

## Square-root LR, target drop 0.08

| Nodes | Steps 17 | Steps 42 | Mean | Speedup | Doubling exponent |
|---|---:|---:|---:|---:|---:|
| 1 | 556 | 612 | 584.0 | 1.00 | — |
| 2 | 252 | 272 | 262.0 | 2.23 | 1.156 |
| 4 | 124 | 132 | 128.0 | 4.56 | 1.033 |
| 8 | 64 | 68 | 66.0 | 8.85 | 0.956 |
| 16 | 36 | 36 | 36.0 | 16.22 | 0.874 |
| 32 | 19 | 20 | 19.5 | 29.95 | 0.885 |

## Interpretation and reproduction

At a drop of 0.08, the endpoint exponent is 0.981 and the smallest doubling exponent is 0.874. The 32-worker run consumes 1,277,952 targets on average versus 1,196,032 at one worker. Superlinear step ratios at small node counts can reflect LR tuning, warm-up, sample order and discrete observations. The single-worker LR was not independently optimized. The deeper targets use the same seeds and trajectories, so these are sensitivity checks. No claim extends beyond 32 workers or to wall-clock performance. At FP16, 1,827,072 trainable entries imply about 3.65 MB per dense gradient upload per worker per step, with a comparable download for a central server.

Run after the previous checkpoints and more12.bin are available. The extra one-worker run extends the original 512-step cap.

    python sync12.py 0 > sync00.jsonl
    python sync12.py 0.3 > sync03.jsonl
    python sync12.py 0.5 > sync05.jsonl
    python sync12.py 0.5 --deep > syncdeep.jsonl
    python sync12.py 0.5 --deep --one > syncone.jsonl
    python sync_summary.py
    python deep_summary.py
