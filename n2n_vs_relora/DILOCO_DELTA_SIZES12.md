# Long, medium, short, and mixed DiLoCo trajectories

Each arm processes 65,536 training targets per outer round for 64 rounds, totaling 4,194,304 targets. One local AdamW step processes 2,048 targets. Delta size in this comparison refers to the number of local steps used to produce the endpoint delta. Each delta sends the same number of FP32 values.

| Arm | Local steps per delta | Deltas per round | Training targets per round |
|---|---|---:|---:|
| Large | 2 × 16 | 2 | 65,536 |
| Medium | 8 × 4 | 8 | 65,536 |
| Small | 32 × 1 | 32 | 65,536 |
| Mixed | 1 × 16 + 16 × 1 | 17 | 65,536 |

All arms start from the same randomly initialized, full-dense 12M GPT for each seed (17 and 42) and use the same FineWeb-Edu train prefix and held-out validation set. Each trajectory starts from the round's common parent with fresh AdamW state. The round-indexed LR schedule is shared across all arms, with peak 0.001, a four-round warmup and cosine decay. The long trajectory in the mixed arm rotates across the first-step batch slots. The server averages raw endpoint deltas with weights proportional to local token counts, followed by one Nesterov outer update (LR 0.5, momentum 0.7). The long delta has half of the aggregation weight in the mixed arm. Validation covers 65,536 targets after each outer update.

## Fixed allocation results

| Arm | Final CE, seed 17 | Final CE, seed 42 | Mean final CE | Rounds to CE ≤ 6.50 | Total FP32 upload (GB) |
|---|---:|---:|---:|---:|---:|
| Large | 6.0546 | 6.0517 | **6.0531** | **12** | 6.132 |
| Medium | 6.3755 | 6.3578 | 6.3667 | 35 | 24.529 |
| Small | 6.6671 | 6.6850 | 6.6761 | Not reached | 98.115 |
| Mixed | 6.1956 | 6.2475 | 6.2215 | 21 | 52.124 |

Rounds to target are the first crossing of the two-seed mean curve. The final CE ranking in both seeds was large, mixed, medium, then small. Medium uploaded 52.9% fewer bytes than mixed over 64 rounds and reached CE 6.50 in 35 rounds versus 21 for mixed. At that target, medium had uploaded 13.414 GB and mixed had uploaded 17.103 GB. Upload figures are logical worker payloads in decimal GB and exclude downloads and network timing.

## Changing the allocation across rounds

The two alternating arms cycle between the large-only and small-only allocations every round. One starts with large-only and the other starts with small-only. Every two rounds, both alternating arms and the original mixed arm produce two 16-step deltas and 32 one-step deltas. This matches training work in every round, the number of deltas of each type over every two rounds, and the total logical FP32 upload over the run. The producer count per round is 2 or 32 in the alternating arms and 17 in the mixed arm. The optimizer settings, token-weighted aggregation and all other training settings are shared.

| Schedule | Mean CE at round 16 | Final CE, seed 17 | Final CE, seed 42 | Mean final CE | Rounds to CE ≤ 6.50 | Rounds to CE ≤ 6.25 |
|---|---:|---:|---:|---:|---:|---:|
| Mixed every round | **6.5734** | 6.1956 | 6.2475 | **6.2215** | 21 | 54 |
| Alternate, large first | 6.6923 | 6.2231 | 6.2254 | 6.2242 | 21 | 53 |
| Alternate, small first | 6.6352 | 6.2107 | 6.2784 | 6.2445 | 24 | 60 |

The large-first schedule ended 0.0027 CE above fixed mixed on average, with a gap of +0.0275 for seed 17 and −0.0221 for seed 42. The small-first schedule ended 0.0230 CE above fixed mixed on average, with higher final CE in both seeds. At round 16 the mixed schedule was ahead of both alternating schedules by 0.0618–0.1189 CE. The better alternating order at the final checkpoint varied by seed.

Each schedule uploads 52.124 GB over 64 rounds. Mixed uploads 0.814 GB every round. Alternation shifts the same two-round upload into 0.096 GB on large-only rounds and 1.533 GB on small-only rounds.

[Raw trajectories and worker allocations](pretrain12_delta_sizes.jsonl)

## Reproduction

Use the original FineWeb-Edu binaries and checked-in tokenizer from [PRETRAIN12.md](PRETRAIN12.md#reproduction). The data preparation used the pinned parquet, tokenizer, training and validation SHA-256 digests. Runs use BF16 computation and FP32 master weights on one RTX 3060 with sequential logical workers.

```bash
python n2n_vs_relora/pretrain12_delta_sizes.py \
  --data-dir /path/to/data --output-dir /path/to/results
```

Use `--arms medium` to rerun only the eight four-step trajectories per round.
