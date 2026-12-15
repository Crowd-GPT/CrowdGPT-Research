# 12M models over 10,485,760 FineWeb-Edu targets

This extends the [short pilot](PILOT12.md) to ten times its token budget. Each method starts from scratch on the same contiguous training prefix, without replay. There are 2,560 updates of 4,096 targets. Each of 40 stages covers 64 updates. Evaluation uses the same 65,536 validation targets after each stage. Seeds 17 and 42 change initialization and reverse method order. The data order stays fixed.

Continuous full training uses one cosine schedule spanning all 2,560 steps. Its first 256 updates therefore differ from the short run. Fixed-A and ReLoRA merge and restart every stage. Fixed-A trains both embeddings densely, freezes newly sampled A factors and learns B. ReLoRA learns both factors on all matrices including embeddings. Both use rank 32. Rotate trains both embeddings and two consecutive blocks per stage, moving forward two blocks cyclically modulo seven. All methods train all vectors. The three partial methods reset AdamW and the learning rate schedule each stage.

PPL is exp(mean validation loss across seeds). Throughput covers synchronized training including merges and optimizer setup for stages 2–40, excluding evaluation and saving. Peak allocated GPU memory includes the resident training token buffer, which is 72 MiB larger than in the short pilot. [Per-stage CSV](long12.csv) includes exact trainable counts.

| Method | Trainable | Loss 17 | Loss 42 | PPL | kTok/s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| continuous | 11,976,960 | 5.3207 | 5.2501 | 197.43 | 340.1 | 750.0 |
| fixed | 2,343,168 | 5.0778 | 5.0665 | 159.52 | 253.5 | 679.9 |
| rotate | 4,604,160 | 5.4980 | 5.4143 | 234.19 | 380.0 | 616.8 |
| relora | 1,396,992 | 5.6554 | 5.6650 | 287.21 | 226.7 | 675.0 |

## Validation PPL by training budget

| Tokens | Full | Fixed-A | Rotate | ReLoRA |
|---:|---:|---:|---:|---:|
| 1,048,576 | 534.93 | 493.54 | 553.21 | 756.38 |
| 2,097,152 | 415.58 | 334.01 | 452.36 | 530.79 |
| 3,145,728 | 358.64 | 249.77 | 391.18 | 468.04 |
| 4,194,304 | 311.00 | 218.60 | 361.30 | 425.45 |
| 5,242,880 | 272.81 | 196.79 | 326.48 | 390.17 |
| 6,291,456 | 250.27 | 185.66 | 302.81 | 365.51 |
| 7,340,032 | 229.52 | 178.28 | 283.94 | 341.96 |
| 8,388,608 | 213.79 | 170.98 | 267.77 | 321.91 |
| 9,437,184 | 204.96 | 171.47 | 258.48 | 304.94 |
| 10,485,760 | 197.43 | 159.52 | 234.19 | 287.21 |

## First validation loss at or below 5.5

| Method | Steps 17 | Seconds 17 | Steps 42 | Seconds 42 |
|---|---:|---:|---:|---:|
| continuous | 1664 | 21.43 | 1536 | 18.68 |
| fixed | 896 | 14.18 | 896 | 14.53 |
| rotate | 2560 | 27.58 | 2240 | 24.19 |
| relora | unreached | — | unreached | — |

The exploratory 5.5 threshold was selected after observing preliminary results. Times include the first stage and exclude evaluations. Crossings are observed only every 64 updates.

Fixed-A achieved 19.2% lower PPL than continuous full training at equal tokens. Despite lower throughput it reached 5.5 in about 14.4 training seconds versus 20.1 for Full. Rotate had the highest throughput but reached that threshold later. All four methods had the same final ordering in both seeds. These results compare complete recipes including embedding treatment, optimizer resets and schedules. They do not isolate the effect of freezing A. Two seeds on one data prefix and less than one target per model parameter leave longer-run convergence open.

Reproduce after data preparation with the commands below. Merged checkpoints use long12-SEED-MODE.pt and pilot12.GPT.

    python long12.py > long12.jsonl
    python summarize_long.py
