# 12M from-scratch DiLoCo and LoRA merge pilot

## Protocol for independent comparisons

Start each run from paired random initializations on the same training stream. Use synchronous large-batch AdamW with one global optimizer update per communication round for the independent codec, backbone-rank, merge and embedding comparisons. Change one experimental factor per comparison and include the corresponding synchronous control. Hold the model, token budget per round, evaluation cadence and optimizer schedule fixed within each pair. See the [independent 12M experiments](INDEPENDENT12.md) for the corresponding results and reproduction command.

Compare DiLoCo directly with synchronous AdamW in a separate full-dense FP32 experiment. At each worker count, match tokens per round across methods. Keep DiLoCo's local steps fixed across worker counts and use a fixed round budget. Vary per-worker batch independently at a fixed worker count in the synchronous comparison. Report validation CE by round, processed tokens, and uploaded bytes at a common loss target.

## Method comparison

Each run processed 4,194,304 identical FineWeb-Edu next-token targets per seed, in the same order, starting from the same random 11,976,960-parameter GPT. Full dense AdamW trained all parameters in a batch of 4,096 tokens with no simulated workers. Full dense DiLoCo also trained all parameters with two logical workers. Fixed-A arms trained rank-8 B matrices, attention and FFN biases, normalization and positional embeddings, plus the designated token embedding coordinates. The rank-64 arm learned a left residual from zero with a shared random orthonormal right basis. Merge arms folded BA into the backbone every 1,048,576 accepted targets, refreshed A, and reset only B's outer momentum. The persistent-basis arm kept A and its momentum for the whole run. The merge comparison therefore measures basis refresh together with the B momentum reset. With persistent A, each projection’s change from initialization is confined to the rank-r span of A. Merging and refreshing A can increase the rank of the cumulative change while retaining the same dense matrix shape.

DiLoCo used outer Nesterov SGD (LR 0.5, momentum 0.7), equal worker weights, and fresh local AdamW on each round. Each worker took 2,048 tokens per update. All methods used BF16 autocast, a 0.001 peak LR, warm-up over 131,072 tokens and cosine decay to 10% of peak. There was no method-specific tuning. The full dense baseline kept its AdamW state continuously. Validation covers 65,536 held-out targets from other documents. The method table shows individual seeds and arithmetic means.

The simulator quantized each DiLoCo endpoint delta with 256-value blocks and BF16 scales, counted the bytes of its Zstd level-3 payload, and aggregated the dequantized delta in FP32. Upload totals cover all workers in decimal MB. They exclude the download of model and trainable snapshots, merge artifacts, protocol overhead and retries. Reported timings are isolated loop measurements on one RTX 4090, excluding validation and including encoding for DiLoCo. Timings for concurrent runs are omitted. The runtime was PyTorch 2.15.0+cu132 and Zstandard CLI 1.5.5.

| Method | Local steps | Trainable params | Seed 17 CE | Seed 42 CE | Mean CE | Upload MB | Serial seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full dense AdamW | — | 11,976,960 | 5.7449 | 5.7292 | 5.7371 | — | 26.4 |
| Full dense DiLoCo | 64 | 11,976,960 | 6.0233 | 5.9779 | 6.0006 | 366.5 | 57.6 |
| Merge + dense embedding | 64 | 1,827,072 | 5.4752 | 5.4679 | 5.4715 | 55.9 | 71.1 |
| Merge + rank-64 embedding | 64 | 516,352 | 6.1886 | 6.1934 | 6.1910 | 15.7 | 67.0 |
| Merge + frozen embedding | 64 | 254,208 | 7.5881 | 7.5280 | 7.5581 | 7.7 | 65.3 |
| Fixed basis + dense embedding | 64 | 1,827,072 | 5.4717 | 5.4663 | 5.4690 | 55.9 | 66.9 |
| Merge + dense embedding | 256 | 1,827,072 | 5.4076 | 5.4113 | 5.4094 | 13.8 | — |
| Merge + rank-64 embedding | 256 | 516,352 | 6.1459 | 6.1467 | 6.1463 | 3.9 | — |

### Bytes to validation targets

These are descriptive thresholds. A dash means either seed failed to reach the threshold within budget. For fair comparison across 64 and 256 local steps, crossings in this table use only shared 1,048,576-token evaluation boundaries. Full dense AdamW sends no worker uploads.

| Method | Local steps | CE ≤ 6.50 token targets / upload MB | CE ≤ 6.25 token targets / upload MB | CE ≤ 6.00 token targets / upload MB |
| --- | ---: | ---: | ---: | ---: |
| Full dense AdamW | — | 1.049M / — | 1.049M / — | 2.097M / — |
| Full dense DiLoCo | 64 | 1.049M / 92.2 | 2.097M / 183.2 | — |
| Merge + dense embedding | 64 | 1.049M / 14.1 | 1.573M / 21.0 | 2.097M / 27.9 |
| Merge + rank-64 embedding | 64 | 2.621M / 9.8 | 3.146M / 11.8 | — |
| Merge + frozen embedding | 64 | — | — | — |
| Fixed basis + dense embedding | 64 | 1.049M / 14.1 | 1.573M / 21.0 | 2.097M / 27.9 |
| Merge + dense embedding | 256 | 1.049M / 3.5 | 1.049M / 3.5 | 2.097M / 6.9 |
| Merge + rank-64 embedding | 256 | 2.097M / 2.0 | 3.146M / 2.9 | — |

### DiLoCo versus synchronous large batches

Each method ran for two seeds, 64 communication rounds and 4,194,304 training targets. Each round had 65,536 tokens across two workers. For both full dense and rank-4 Fixed-A backbones, DiLoCo ran 16 local AdamW updates per worker and one Nesterov outer update per round. The synchronous arm accumulated gradients at the same weights across all microbatches, then took one persistent AdamW update per round. This gives synchronous AdamW 64 optimizer updates. All methods trained a dense tied token embedding and exchanged FP32 vectors for this comparison. The table counts one logical upload vector per worker per round. Physical collective bandwidth, downloads and network latency are excluded.

| Parameterization and method | Peak LR | Seed 17 CE | Seed 42 CE | Mean CE | Upload MB | First round CE ≤ 6.50 (17 / 42) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank 4 / DiLoCo | 0.001 | 5.6385 | 5.6318 | 5.6352 | 891.42 | 12 / 12 |
| Rank 4 / synchronous large batch | 0.001 | 6.9405 | 6.9348 | 6.9376 | 891.42 | — / — |
| Rank 4 / synchronous large batch | 0.004 | 6.7428 | 6.6515 | 6.6972 | 891.42 | — / — |
| Full dense / DiLoCo | 0.001 | 6.0798 | 6.1091 | 6.0944 | 6,132.20 | 12 / 12 |
| Full dense / synchronous large batch | 0.001 | 6.9142 | 6.8290 | 6.8716 | 6,132.20 | — / — |
| Full dense / synchronous large batch | 0.004 | 6.9622 | 6.9646 | 6.9634 | 6,132.20 | — / — |

DiLoCo had lower final CE at the shared round and token budgets for both parameterizations. The ordinary full-dense AdamW reference reached 5.7371 with the same tokens, a smaller batch of 4,096 tokens, and 1,024 optimizer updates. The large-batch results cover two peak learning rates and the pilot's existing token-based warm-up schedule.

[FP32 DiLoCo and large-batch raw logs](pretrain12_large_batch.jsonl)

## Node scaling at a fixed token budget

The rank-64 merge arm used 16 local steps at each worker count and the same aggregate token budget, seed, data order and one-million-token merge cadence. Increasing worker count increased the effective global token batch per round, from 32,768 at 1 worker to 1,048,576 at 32. Validation ran after each round. This is a fixed-local-work scaling experiment, with quality also compared at equal total tokens.

| Workers | Tokens per round | Total rounds | Seed 17 CE | Seed 42 CE | Mean CE | Upload MB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32,768 | 128 | 6.1409 | 6.1136 | 6.1273 | 64.7 |
| 2 | 65,536 | 64 | 6.2185 | 6.2281 | 6.2233 | 64.3 |
| 4 | 131,072 | 32 | 6.5135 | 6.4603 | 6.4869 | 63.8 |
| 8 | 262,144 | 16 | 6.8871 | 6.9004 | 6.8937 | 61.0 |
| 16 | 524,288 | 8 | 6.9743 | 6.9742 | 6.9742 | 61.0 |
| 32 | 1,048,576 | 4 | 7.0578 | 7.0607 | 7.0592 | 61.2 |

The endpoint exponent of final validation CE at equal total tokens is +0.0409, using log₂(CE(32) / CE(1)) / log₂(32). It is a descriptive loss ratio across the two endpoints.

### Scaling exponent at a common validation loss

For each target, R(N) is the mean number of rounds to the first observed crossing over the two seeds. The doubling exponent is log₂(R(N/2) / R(N)). An exponent of 1 means half as many rounds for twice the workers. The worker-count sweep ran up to three independent configurations on the same GPU in parallel, so runtime from those logs includes contention and is excluded from scaling estimates. Round counts are discrete, particularly at high worker counts. A dash means one or both seeds missed the target or the previous worker count was unavailable.

| Target CE | Workers | R(N) | Doubling exponent | Mean tokens to target |
| ---: | ---: | ---: | ---: | ---: |
| 7.50 | 1 | 3.0 | — | 98,304 |
| 7.50 | 2 | 2.0 | 0.585 | 131,072 |
| 7.50 | 4 | 2.0 | 0.000 | 262,144 |
| 7.50 | 8 | 2.0 | 0.000 | 524,288 |
| 7.50 | 16 | 1.0 | 1.000 | 524,288 |
| 7.50 | 32 | 1.0 | 0.000 | 1,048,576 |
| 7.00 | 1 | 8.5 | — | 278,528 |
| 7.00 | 2 | 6.0 | 0.503 | 393,216 |
| 7.00 | 4 | 3.5 | 0.778 | 458,752 |
| 7.00 | 8 | 2.0 | 0.807 | 524,288 |
| 7.00 | 16 | 3.5 | -0.807 | 1,835,008 |
| 7.00 | 32 | 2.0 | 0.807 | 2,097,152 |
| 6.75 | 1 | 16.5 | — | 540,672 |
| 6.75 | 2 | 15.0 | 0.138 | 983,040 |
| 6.75 | 4 | 14.5 | 0.049 | 1,900,544 |
| 6.75 | 8 | — | — | — |
| 6.75 | 16 | — | — | — |
| 6.75 | 32 | — | — | — |
| 6.50 | 1 | 26.0 | — | 851,968 |
| 6.50 | 2 | 24.5 | 0.086 | 1,605,632 |
| 6.50 | 4 | — | — | — |
| 6.50 | 8 | — | — | — |
| 6.50 | 16 | — | — | — |
| 6.50 | 32 | — | — | — |
| 6.25 | 1 | 66.0 | — | 2,162,688 |
| 6.25 | 2 | 56.0 | 0.237 | 3,670,016 |
| 6.25 | 4 | — | — | — |
| 6.25 | 8 | — | — | — |
| 6.25 | 16 | — | — | — |
| 6.25 | 32 | — | — | — |
| 6.00 | 1 | — | — | — |
| 6.00 | 2 | — | — | — |
| 6.00 | 4 | — | — | — |
| 6.00 | 8 | — | — | — |
| 6.00 | 16 | — | — | — |
| 6.00 | 32 | — | — | — |

## Node scaling at a fixed round budget

Each worker count used 16 communication rounds and 16 local steps per round with the rank-8 merge backbone, rank-64 embedding and seed 17. The workers processed 2,048 tokens per local step, so the aggregate token budget grew in proportion to the worker count. Merge and basis refresh took place after rounds 4, 8 and 12 in every condition. The cosine schedule spanned the 16 rounds, with a warm-up fixed at 131,072 tokens. Validation ran after every round. All runs used the same initialization and ordered training stream, consuming longer prefixes at higher worker counts. Independent worker-count configurations ran concurrently on one GPU.

| Workers | Tokens by round 16 | CE at round 4 | CE at round 8 | CE at round 16 | Upload MB by round 16 | First round CE ≤ 7.00 | First round after which CE stayed ≤ 7.00 through round 16 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 524,288 | 7.0856 | 7.0062 | 6.9541 | 7.56 | 10 | 10 |
| 2 | 1,048,576 | 7.0719 | 6.9860 | 6.9288 | 15.19 | 6 | 6 |
| 4 | 2,097,152 | 7.0556 | 6.9807 | 6.9250 | 30.48 | 2 | 6 |
| 8 | 4,194,304 | 7.0284 | 6.9703 | 6.8871 | 61.10 | 2 | 6 |
| 16 | 8,388,608 | 7.0438 | 6.9729 | 6.9193 | 121.42 | 6 | 6 |
| 32 | 16,777,216 | 7.0325 | 6.9677 | 6.8992 | 243.00 | 5 | 5 |

Using rounds to sustained CE ≤ 7.00, the doubling exponents are 0.737, 0, 0, 0 and 0.263 from 1→2 through 16→32 workers. All configurations finish above CE 6.75. Eight workers give the lowest round-16 CE in this seed. The 32-worker run consumes four times as many tokens as the eight-worker run and has higher final CE.

[Fixed-round DiLoCo scaling raw logs](pretrain12_scaling_rounds.jsonl)

## Lower-rank ablations

These runs reused method-comparison seed 17 and the 4,194,304-token budget, with two workers and 64 local steps. Rank-32 uses the first 32 directions of the same random basis construction as rank-64. The backbone rank-4 and rank-8 pair both use dense token embeddings. Reported loss and upload are end-of-budget outcomes for one seed.

| Backbone rank | Token embedding | Trainable params | Final CE | Total worker upload MB |
| ---: | --- | ---: | ---: | ---: |
| 8 | Dense | 1,827,072 | 5.4752 | 55.90 |
| 4 | Dense | 1,741,056 | 5.4827 | 53.32 |
| 8 | Rank 64 | 516,352 | 6.1886 | 15.71 |
| 8 | Rank 32 | 385,280 | 6.3640 | 11.65 |

### Paired rank-4 basis comparison

Each pair starts from the same random weights and A and trains dense tied token embeddings along with rank-4 backbone B matrices. Both logical workers share A. Each seed processes 4,194,304 identical targets in the same order within each pair. A stays fixed throughout the fixed-A runs. At each scheduled merge, the other run folds BA into the backbone, samples a new shared A and zeros B and its outer momentum. Both schedules skip a merge at the final round. The merge intervals of four and sixteen rounds at 16 local steps yield 15 and 3 basis refreshes respectively.

| Local steps | Round budget | Basis schedule | Seed 17 CE | Seed 42 CE | Mean CE | Upload MB | First round CE ≤ 6.00 (17 / 42) | First round CE ≤ 5.80 (17 / 42) |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 16 | Fixed A | 5.4695 | 5.4731 | 5.4713 | 53.33 | 6 / 6 | 8 / 8 |
| 64 | 16 | Merge every 4 rounds | 5.4827 | 5.4756 | 5.4792 | 53.31 | 7 / 6 | 8 / 8 |
| 16 | 64 | Fixed A | 5.6384 | 5.6324 | 5.6354 | 222.31 | 25 / 25 | 37 / 36 |
| 16 | 64 | Fixed A, B outer momentum reset every 16 rounds | 5.6364 | 5.6295 | 5.6330 | 222.31 | 25 / 25 | 36 / 36 |
| 16 | 64 | Merge every 16 rounds | 5.6579 | 5.6503 | 5.6541 | 222.31 | 25 / 24 | 39 / 39 |
| 16 | 64 | Merge every 4 rounds | 5.6426 | 5.6332 | 5.6379 | 222.19 | 24 / 24 | 36 / 36 |

| Round at 16 local steps | Mean CE fixed A | Mean CE merge every 16 rounds | Mean CE merge every 4 rounds |
| ---: | ---: | ---: | ---: |
| 4 | 7.0536 | 7.0536 | 7.0536 |
| 8 | 6.8304 | 6.8304 | 6.8711 |
| 16 | 6.2347 | 6.2346 | 6.2205 |
| 24 | 6.0095 | 6.0067 | 5.9846 |
| 32 | 5.8588 | 5.8647 | 5.8453 |
| 40 | 5.7647 | 5.7695 | 5.7521 |
| 48 | 5.6997 | 5.7178 | 5.6933 |
| 56 | 5.6534 | 5.6832 | 5.6537 |
| 64 | 5.6354 | 5.6541 | 5.6379 |

With 16 local steps, the four-round merge schedule reached CE 6.00 at round 24 in both seeds, one round before fixed A. The fixed-A conditions had the lowest final CE in both seeds under both local-step horizons. The momentum-only ablation preserved A, B and the backbone weights when clearing the B outer momentum. It slightly improved final loss in both seeds. The final loss gap is therefore associated with the other operations bundled into merge and refresh, including the new basis and the re-anchored B update. At equal training tokens, 64 local steps reduced the fixed-A upload by a factor of 4.17 and yielded a lower final CE than 16 local steps. Changing the local horizon also changes the frequency of local AdamW resets and outer updates. The worker upload totals exclude the merge distribution and all other downloads.

[Paired rank-4 raw logs](pretrain12_rank4.jsonl)

### Rank 4 at 16.8M training tokens

Both seeds restarted from scratch at 16,777,216 training targets with the LR schedule stretched to the new budget. The two workers kept 16 local steps for 256 rounds. The merge condition refreshed A after every 16 rounds, 15 times in total. Validation ran every four rounds. The same held-out split and core method settings were used.

| Round | Training targets | Fixed A seed 17 | Fixed A seed 42 | Merge seed 17 | Merge seed 42 | Fixed A mean CE | Merge mean CE | Merge minus fixed CE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 2,097,152 | 5.8331 | 5.8179 | 5.8290 | 5.8240 | 5.8255 | 5.8265 | +0.0010 |
| 64 | 4,194,304 | 5.5770 | 5.5785 | 5.5897 | 5.5901 | 5.5778 | 5.5899 | +0.0121 |
| 128 | 8,388,608 | 5.4764 | 5.4674 | 5.5056 | 5.4991 | 5.4719 | 5.5023 | +0.0305 |
| 192 | 12,582,912 | 5.4406 | 5.4247 | 5.4472 | 5.4501 | 5.4326 | 5.4487 | +0.0161 |
| 256 | 16,777,216 | 5.4062 | 5.3989 | 5.4202 | 5.4275 | 5.4025 | 5.4239 | +0.0213 |

Both methods first reached CE 5.80 at round 36 in both seeds. Fixed A first reached CE 5.50 at round 104 in both seeds. Merge first reached it at round 140 and 128 in seeds 17 and 42. The mean worker upload was 890.96 MB for fixed A and 890.62 MB for merge. The four-round merge cadence was tested at 4.2M tokens only.

[Extended rank-4 raw logs](pretrain12_rank4_extended.jsonl)

## Eight-worker heterogeneous profile

The lightweight test used seed 17 and the strongest embedding treatment from the paired method runs, a dense tied table on periodic-merge Fixed-A. Both arms trained for 2,097,152 targets over eight rounds with the same tokens per round. Each worker used the same A for its layer and merge interval. The equal arm assigned 16 local steps to every worker. The adaptive arm assigned 8, 10, 12, 15, 17, 19, 22 and 25. The coordinator weighted endpoints by their valid-token counts.

This is single-GPU training with modeled node speeds and uplinks. Compute rates were 40,000 tokens/s multiplied by 0.55, 0.65, 0.80, 1.00, 1.15, 1.25, 1.45 and 1.65. Uplinks were 10, 20, 30, 50, 75, 100, 150 and 200 Mbit/s. Modeled round time takes the slowest worker's assigned compute time plus its actual compressed payload divided by its assumed uplink rate. It excludes server ingress contention, downloads, latency and codec time. The validation loss and encoded byte counts come from training runs rather than the timing model.

| Allocation | Final CE | Total worker upload MB | First round at CE ≤ 6.90 | Modeled compute + uplink seconds |
| --- | ---: | ---: | ---: | ---: |
| Equal | 6.8596 | 110.98 | 8 | 22.97 |
| Speed-adaptive | 6.8700 | 110.09 | 8 | 16.07 |

## Reproduction

Use the FineWeb-Edu parquet URL and pinned SHA-256 from [prepare.py](prepare.py). With the checked-in [tokenizer](tokenizer.json), read the first batch of 8,192 text rows, use rows 0–255 for validation and rows 256–8,191 for training, and concatenate each document's token IDs followed by token 0 to a little-endian uint16 binary. The exact input digests are shown below.

| Input | SHA-256 |
| --- | --- |
| Parquet | `b1ba7b2ce4cb5ea6ef42dca40263eabb85f37700d01693a68e9b30a31d78e871` |
| Tokenizer | `86425c990b9823389ea9f526eb94c3bd70af78ce6312b26164c649067064681e` |
| train.bin | `833ce3a8c63f73f4d6477a8e672068491b3cba9cec7ab3bad8393f6fa7c4e9b6` |
| val.bin | `845a62ce8fb0386b7e7afc64ba4e3b2ff801dbac7b64e11ddebde20428123b3c` |

From the repository root, with the prepared data directory, CUDA PyTorch, NumPy and the `zstd` command:

```bash
python n2n_vs_relora/pretrain12.py --data-dir /path/to/data > methods.jsonl
python n2n_vs_relora/pretrain12.py --data-dir /path/to/data \
  --arms merge_dense merge_rank64 --jobs 3 --horizon 256 --eval-tokens 1048576 >> methods.jsonl
python n2n_vs_relora/pretrain12.py --data-dir /path/to/data \
  --arms merge_rank64 --workers 1 2 4 8 16 32 --jobs 3 --horizon 16 --eval-tokens 0 > scaling.jsonl
```

[Training runner](pretrain12.py) · [Method comparison raw logs](pretrain12_methods.jsonl) · [Scaling raw logs](pretrain12_scaling.jsonl)

The synchronous comparison and matching DiLoCo runs used the original training and validation binaries.

```bash
sync=(--data-dir /path/to/data --seeds 17 42 --horizon 16 --eval-tokens 0 --codec fp32)
python n2n_vs_relora/pretrain12.py "${sync[@]}" \
  --arms fixed_r4_dense full_diloco --jobs 3 > diloco-fp32.jsonl
for lr in 0.001 0.004; do
  python n2n_vs_relora/pretrain12.py "${sync[@]}" \
    --arms batch_r4_dense batch_dense --lr "$lr" --jobs 2 > "large-batch-fp32-$lr.jsonl"
done
```

The lower-rank and heterogeneous follow-ups used the same data preparation.

```bash
python n2n_vs_relora/pretrain12.py --data-dir /path/to/data \
  --arms merge_rank32 merge_r4_dense --seeds 17 --jobs 2 > lower_rank.jsonl
common=(--data-dir /path/to/data --arms merge_dense --seeds 17 --workers 8
  --horizon 16 --tokens 2097152 --eval-tokens 0 --node-profile)
python n2n_vs_relora/pretrain12.py "${common[@]}" > hetero.jsonl
python n2n_vs_relora/pretrain12.py "${common[@]}" \
  --worker-steps 8 10 12 15 17 19 22 25 >> hetero.jsonl
```

[Lower-rank raw logs](pretrain12_lower_rank.jsonl) · [Heterogeneous profile raw logs](pretrain12_hetero.jsonl)

For the paired rank-4 runs, use the original 8,192-document preparation. The 64-local-step pair used the default evaluation cadence, already equal to one evaluation per round. Each command writes the full trajectory for its conditions.

```bash
rank4=(--data-dir /path/to/data --seeds 17 42)
python n2n_vs_relora/pretrain12.py "${rank4[@]}" \
  --arms fixed_r4_dense merge_r4_dense --horizon 64 --eval-tokens 0 --jobs 3 > rank4-local64.jsonl
python n2n_vs_relora/pretrain12.py "${rank4[@]}" \
  --arms fixed_r4_dense merge_r4_dense --horizon 16 --eval-tokens 0 --jobs 3 > rank4-local16.jsonl
python n2n_vs_relora/pretrain12.py "${rank4[@]}" \
  --arms merge_r4_dense --horizon 16 --eval-tokens 0 --merge-tokens 262144 --jobs 2 > rank4-local16-frequent.jsonl
python n2n_vs_relora/pretrain12.py "${rank4[@]}" \
  --arms fixed_r4_dense_reset --horizon 16 --eval-tokens 0 --jobs 2 > rank4-momentum-reset.jsonl
```

For the extended rank-4 pair and the fixed-round scaling sweep, extend the training split to rows 256–16,383 of the same parquet file, with the original validation file and tokenizer. The extended training binary contains 22,320,153 tokens and has SHA-256 `f43da7665849d629941987fb1a4626b0027933fb44d03a75d4d0eb7102b80070`. Its prefix is identical to the original training binary.

```bash
python n2n_vs_relora/pretrain12.py --data-dir /path/to/extended-data \
  --arms fixed_r4_dense merge_r4_dense --seeds 17 42 --horizon 16 \
  --tokens 16777216 --eval-tokens 262144 --jobs 3 > rank4-256-rounds.jsonl
for arm in merge_rank64 batch_rank64; do
  for workers in 1 2 4 8 16 32; do
    round_tokens=$((workers * 16 * 2048))
    python n2n_vs_relora/pretrain12.py --data-dir /path/to/extended-data \
      --arms "$arm" --seeds 17 --workers "$workers" --horizon 16 \
      --tokens "$((16 * round_tokens))" --merge-tokens "$((4 * round_tokens))" \
      --eval-tokens 0 > "scaling-rounds-$arm-$workers.jsonl"
  done
done
```
