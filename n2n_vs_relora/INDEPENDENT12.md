# Independent 12M pretraining comparisons

See the [long-run comparison](LONG_COMPARISONS12.md) for the synchronous rank-4 crossover and the full-dense method comparison over 67,108,864 targets.
See the [fixed-round DiLoCo allocation comparison](DILOCO_ROUND_TOKENS12.md) for experiments with variable tokens per worker and per round.

Each run starts from random weights in the 11,976,960-parameter GPT. Paired runs see the same ordered FineWeb-Edu prefix and start from identical effective weights at each seed. The held-out split covers 65,536 validation targets. Results use seed 17 and seed 42. A separate seed, 73, selects peak LR from 0.001, 0.003 and 0.006 at four logical workers using final validation cross-entropy. The data and validation split are shared across seeds.

One RTX 4090 simulates all logical workers and runs up to four independent trials concurrently. Synchronous AdamW averages worker gradients and takes one optimizer update per communication round. DiLoCo aggregates local endpoint deltas with Nesterov outer SGD. Both use BF16 autocast for training and FP32 master parameters. Upload figures count logical worker payload bytes in decimal MB. Real network timings and server-to-worker traffic are outside these measurements.

## Full-dense DiLoCo versus synchronous AdamW

Each worker count uses 32 communication rounds, full dense training, FP32 uploads and 1,024 tokens per local batch. DiLoCo takes 16 local AdamW updates per worker and one outer update per round. Synchronous AdamW accumulates gradients over the same tokens, then takes one global update. Both selected peak LR 0.001 at four workers, and use that rate at every worker count with a four-round warmup. Total training tokens grow with worker count and are identical across the two methods at each size. Each logical worker uploads one vector per round in both arms. The one-worker method comparison retains the respective optimizer rules.

| Workers | Training tokens | DiLoCo final CE | Synchronous final CE | Rounds to 7.50, DiLoCo / sync | Rounds to 7.00, DiLoCo / sync |
|---:|---:|---:|---:|---:|---:|
| 1 | 524,288 | 6.5284 | 6.9763 | 2 / 5 | 6 / 21 |
| 2 | 1,048,576 | 6.4261 | 6.9571 | 2 / 5 | 5 / 17 |
| 4 | 2,097,152 | 6.3591 | 6.9458 | 2 / 5 | 5 / 16 |
| 8 | 4,194,304 | 6.3434 | 6.9456 | 2 / 5 | 5 / 15 |
| 16 | 8,388,608 | 6.3086 | 6.9330 | 2 / 5 | 5 / 15 |
| 32 | 16,777,216 | 6.2918 | 6.9138 | 2 / 5 | 5 / 12 |

DiLoCo had lower CE at every worker count after 32 rounds. It takes more local optimizer updates per round, so this measures communication-round efficiency. At CE 7.00, synchronous AdamW scaled from 21 to 12 rounds and DiLoCo scaled from six to five. For each doubling, the exponent is `log2(rounds_previous / rounds_next)`. At this target the synchronous exponents are 0.305, 0.087, 0.093, 0.000 and 0.322. The DiLoCo exponents are 0.263 and then zero for the remaining doublings. At CE 7.50 all doubling exponents are zero.

### More workers versus a larger batch on one worker

The synchronous comparison matches model, data, schedule, global batch and number of optimizer updates. Each multiple compares that many workers at 1,024 tokens per local batch with one worker accumulating the same total tokens. Both run one optimizer update per round.

| Global batch per round | Distributed final CE | One-worker final CE | Rounds to 7.00, both |
|---:|---:|---:|---:|
| 16,384 | 6.9763 | 6.9763 | 21 |
| 32,768 | 6.9571 | 6.9570 | 17 |
| 65,536 | 6.9458 | 6.9458 | 16 |
| 131,072 | 6.9456 | 6.9456 | 15 |
| 262,144 | 6.9330 | 6.9331 | 15 |
| 524,288 | 6.9138 | 6.9138 | 12 |

The final mean CE gaps are within 0.0001, and the maximum mean gap anywhere in the 32-round curves is 0.000167. Synchronous gradient averaging is mathematically equivalent to accumulating the same unquantized batch. Finite-precision reduction order can change the result slightly. With the global batch held fixed, distributing its examples changes how compute and communication are scheduled. This one-GPU experiment measures loss by round.

## Independent synchronous comparisons

The synchronous ablations use four workers, 32,768 training targets per round and 128 global optimizer updates, for 4,194,304 targets. Each worker accumulates gradients over its 8,192 targets before upload. The rank-32 control selected peak LR 0.003, which is held fixed across these comparisons. The cosine schedule uses a four-round warmup. Validation runs every round. A threshold round is the first round where the mean CE of the two seeds reaches the target.

### Backbone rank

All rank variants maintain the same tied dense token embedding and a persistent A. Smaller ranks use the leading rows of the same sampled rank-32 basis in each projection. The full-dense reference trains all projections and uses the same schedule.

| Backbone | Trainable parameters | Final CE, seed 17 | Final CE, seed 42 | Mean CE | Rounds to 6.50 | Total upload MB |
|---|---:|---:|---:|---:|---:|---:|
| Full dense | 11,976,960 | 6.5853 | 6.3835 | 6.4844 | 125 | 24,528.8 |
| Rank 32 | 2,343,168 | 6.2793 | 6.2522 | 6.2657 | 101 | 4,798.8 |
| Rank 16 | 1,999,104 | 6.1295 | 6.1005 | 6.1150 | 81 | 4,094.2 |
| Rank 8 | 1,827,072 | 6.0041 | 6.0096 | 6.0069 | 77 | 3,741.8 |
| Rank 4 | 1,741,056 | 5.9986 | 5.9606 | 5.9796 | 76 | 3,565.7 |

Rank 4 gave the lowest CE in both seeds at this budget. The comparison uses a common learning rate and 128 updates. Rank-specific tuning and longer-budget ordering remain open.

#### DiLoCo versus synchronous AdamW at each rank

The paired method comparison uses four logical workers, 32,768 tokens per round, 128 rounds and the same ordered 4,194,304 targets from random initialization. Each rank uses the same initial backbone and sampled A in both methods. A stays fixed throughout training. Token and position embeddings are trained densely, and both methods use FP32 uploads.

DiLoCo takes 16 local AdamW updates of 512 targets per worker per round, then aggregates deltas. Synchronous AdamW accumulates gradients across the round and takes one global update. Both use peak LR 0.003 and the same cosine schedule with a four-round warmup. This keeps the earlier synchronous rank sweep as the common-LR reference. The full-dense controls train all backbone parameters on both sides.

| Backbone | DiLoCo final CE | Synchronous final CE | Rounds to 6.50, DiLoCo / sync | Rounds to 6.00, DiLoCo / sync |
|---|---:|---:|---:|---:|
| Rank 32 | 6.2474 | 6.2657 | 46 / 101 | — / — |
| Rank 16 | 6.2852 | 6.1150 | 37 / 81 | — / — |
| Rank 8 | 6.2177 | 6.0069 | 28 / 77 | — / — |
| Rank 4 | 6.2393 | 5.9796 | 26 / 76 | — / 123 |
| Full dense | 6.4695 | 6.4844 | 104 / 125 | — / — |

DiLoCo reached CE 6.50 earlier at every rank. Synchronous AdamW finished lower in both seeds at ranks 4, 8 and 16. At rank 32 and full dense, the final mean gap is under 0.02 and the winning method differs by seed. The earlier synchronous rank-32 calibration selected the common LR.

The [new DiLoCo trajectories](pretrain12_rank_methods.jsonl) match the synchronous trajectories in the [original experiment log](pretrain12_independent.jsonl) by rank and seed.

Reproduce the DiLoCo runs with the same data directory used below. Group the output by arm and seed.

```bash
python n2n_vs_relora/pretrain12.py --data-dir /path/to/extended-data \
  --arms fixed_r4_dense fixed_dense fixed_r16_dense fixed_r32_dense full_diloco \
  --seeds 17 42 --workers 4 --horizon 16 --worker-batch-tokens 512 \
  --tokens 4194304 --lr 0.003 --codec fp32 --backbone-basis-rank 32 \
  --warmup-rounds 4 --eval-tokens 0 --jobs 4
```

#### Trainable A and B

The synchronous rank-4 and rank-32 controls both start with random A and zero B. The trainable-A arms use the same initial factors, frozen random backbone, dense tied embeddings, data and optimizer schedule. At each rank the sole intervention is allowing AdamW to update A as well as B. The adapter output remains `B @ A`. Both variants keep the backbone unchanged throughout training and use FP32 gradient uploads.

| Rank | Trainable factors | Trainable parameters | Final CE, seed 17 | Final CE, seed 42 | Mean CE | Rounds to 6.50 | Total upload MB |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | B | 1,741,056 | 5.9986 | 5.9606 | 5.9796 | 76 | 3,565.7 |
| 4 | A and B | 1,805,568 | 6.2052 | 6.1694 | 6.1873 | 90 | 3,697.8 |
| 32 | B | 2,343,168 | 6.2793 | 6.2522 | 6.2657 | 101 | 4,798.8 |
| 32 | A and B | 2,859,264 | 6.6425 | 6.8458 | 6.7442 | — | 5,855.8 |

At common peak LR 0.003, learning A increased final loss at both ranks in both seeds. The mean increase was 0.2077 CE at rank 4 and 0.4784 CE at rank 32, with 3.71% and 22.03% more uploaded bytes. The result isolates trainability of A with the same optimizer settings and adapter scale. [Trainable-A trajectories](pretrain12_train_ab.jsonl)

```bash
python n2n_vs_relora/pretrain12.py --data-dir /path/to/extended-data \
  --arms batch_ab_r4_dense batch_ab_r32_dense --seeds 17 42 --workers 4 \
  --horizon 8 --worker-batch-tokens 1024 --tokens 4194304 --lr 0.003 \
  --codec fp32 --backbone-basis-rank 32 --warmup-rounds 4 \
  --sync-chunk-sequences 64 --eval-tokens 0 --jobs 2
```

### Permanent versus refreshed A

Both runs use rank 32, dense embeddings, FP32 gradient uploads and the same initial A. The refresh arm merges BA into the backbone and replaces A after rounds 32, 64 and 96. It zeros B and discards B's AdamW state at each refresh.

| A policy | Final CE, seed 17 | Final CE, seed 42 | Mean CE | Rounds to 6.50 | Upload MB to 6.50 |
|---|---:|---:|---:|---:|---:|
| Permanent | 6.2793 | 6.2522 | 6.2657 | 101 | 3,786.6 |
| Merge and refresh | 6.2539 | 6.2852 | 6.2695 | 90 | 3,374.2 |

Refreshing reached CE 6.50 earlier in both seeds, with individual crossings of 89 and 91 rounds versus 103 and 97. Final CE rankings reversed across seeds. The result measures the full refresh policy, including B reinitialization and optimizer state reset.

### Low-rank tied token embeddings

All arms use a rank-32 backbone and permanent A. Each low-rank arm freezes the initial random token table and learns a residual with a fixed orthonormal right basis. Input lookup and the output classifier share the resulting table. Positional embeddings remain dense.

| Token embedding | Mean final CE | Rounds to 7.00 | Upload MB to 7.00 | Rounds to 6.50 | Total upload MB |
|---|---:|---:|---:|---:|---:|
| Dense | 6.2657 | 45 | 1,687.1 | 101 | 4,798.8 |
| Rank-64 residual | 6.7515 | 18 | 297.3 | — | 2,114.5 |
| Rank-32 residual | 6.8201 | 18 | 259.6 | — | 1,846.0 |

The low-rank residuals reached CE 7.00 earlier and with fewer uploaded bytes. Neither reached 6.50 within 128 rounds. The quality target determines whether this embedding parametrization saves bytes to target.

### Gradient upload codec

The rank-32 backbone, permanent A and dense token embedding are shared across the four runs per seed. The quantized formats all use 256-value blocks with one BF16 max scale per block and Zstd level 3. E4M3 uses the E4M3FN representation. Quantize each worker gradient before averaging. FP32 uses the uncompressed gradient as the reference. The model's compute precision is shared across formats.

| Codec | Final CE, seed 17 | Final CE, seed 42 | Mean CE | Rounds to 6.50 | Upload MB to 6.50 | Total upload MB |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 6.2793 | 6.2522 | 6.2657 | 101 | 3,786.6 | 4,798.8 |
| Int8 | 6.2779 | 6.2529 | 6.2654 | 101 | 595.8 | 811.8 |
| E4M3 | 6.2787 | 6.2513 | 6.2650 | 101 | 653.7 | 872.9 |
| E5M2 | 6.2674 | 6.2546 | 6.2610 | 99 | 509.9 | 705.0 |

E5M2 uploaded 13.2% fewer bytes than Int8 through round 128 and 14.4% fewer to CE 6.50. The four final means are within 0.005 CE, with different winners by seed. The main observed difference is compressed payload size for these gradients.

## Reproduction

Seed-73 calibration used the same protocol as each corresponding comparison. Lowest final CE in each row selected the LR.

| Calibration run | LR 0.001 | LR 0.003 | LR 0.006 |
|---|---:|---:|---:|
| Full dense, synchronous AdamW | **6.9613** | 6.9762 | 6.9813 |
| Full dense, DiLoCo | **6.3553** | 6.4462 | 6.6598 |
| Rank 32, synchronous AdamW | 6.3577 | **6.2266** | 6.3328 |

Use the [extended FineWeb-Edu split and tokenizer](PRETRAIN12.md#reproduction). Its training stream contains 22,320,153 tokens and has SHA-256 `f43da7665849d629941987fb1a4626b0027933fb44d03a75d4d0eb7102b80070`. Validation has SHA-256 `845a62ce8fb0386b7e7afc64ba4e3b2ff801dbac7b64e11ddebde20428123b3c`.

```bash
python n2n_vs_relora/pretrain12_independent.py \
  --data-dir /path/to/extended-data --output-dir /path/to/results --parallel 4
```

[Per-round log](pretrain12_independent.jsonl) contains 4,545 observations from 65 trials, including calibration. The `trial` field identifies each configuration and seed.
