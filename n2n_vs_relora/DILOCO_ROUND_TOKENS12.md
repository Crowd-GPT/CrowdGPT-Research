# DiLoCo with a fixed round budget and variable tokens per worker

The comparison uses four logical workers and 64 outer rounds, from random initialization of the same full-dense 12M model. Every worker processes 2,048 tokens per local AdamW step and takes at least four steps per round. The minimum accepted work is therefore 8,192 tokens per worker and 32,768 tokens in total. DiLoCo averages worker endpoint deltas weighted by their token counts and applies the same Nesterov outer update in every arm. All arms upload one full FP32 delta per worker per round.

The fixed minimum arm takes four steps per worker throughout. Variable arms process 32,768, 40,960, 57,344 or 65,536 tokens per round. Each amount appears exactly once in every four-round block, in a seed-specific shuffled order shared by the two variable arms. The fixed matched-work controls process 49,152 tokens per round, the mean work of the variable arms. In the unequal-work pair, the cumulative step counts match separately for each worker.

| Arm | Worker steps within each round | Total training targets |
|---|---|---:|
| Fixed minimum | 4 / 4 / 4 / 4 | 2,097,152 |
| Fixed matched, equal | 6 / 6 / 6 / 6 | 3,145,728 |
| Fixed matched, unequal | 4 / 5 / 7 / 8 | 3,145,728 |
| Variable, equal | Each worker takes 4, 5, 7 or 8 steps | 3,145,728 |
| Variable, unequal | 4/4/4/4, 4/4/5/7, 4/6/8/10 or 4/6/11/11 | 3,145,728 |

The learning rate is indexed by outer round and shared by all arms, with peak 0.001, four rounds of warmup and cosine decay. Each seed starts with identical weights and consumes the same ordered FineWeb-Edu prefix up to its token budget. Validation runs after every outer update on 65,536 held-out targets. The two seeds are 17 and 42.

## Results

| Arm | Final CE, seed 17 | Final CE, seed 42 | Mean CE after 64 rounds | Rounds to 6.50 | Mean targets to 6.50 |
|---|---:|---:|---:|---:|---:|
| Fixed minimum | 6.4199 | 6.3915 | 6.4057 | 41 | 1,343,488 |
| Fixed matched, equal | 6.3216 | 6.3462 | 6.3339 | 25 | 1,228,800 |
| Fixed matched, unequal | 6.2862 | 6.3000 | **6.2931** | 24 | 1,179,648 |
| Variable, equal | 6.3293 | 6.3487 | 6.3390 | 28 | 1,376,256 |
| Variable, unequal | 6.3067 | 6.3295 | 6.3181 | 24 | 1,179,648 |

Rounds to target are the first crossing of the mean validation curve. Every arm uploads 12.264 GB of logical worker payloads over 64 rounds. The variable unequal arm improves on the minimum-work arm by 0.0876 CE and reduces the rounds to CE 6.50 from 41 to 24. It processes 50% more tokens over the full 64 rounds.

At matched cumulative tokens, variation raises final CE by 0.0051 with equal workers and by 0.0250 with unequal workers. Both seed pairs have the same ordering. With the same varying work every round, unequal worker allocations reduce final CE by 0.0209 relative to equal worker allocations. That comparison holds the per-round totals fixed and varies both the division of local optimizer steps and the resulting token-weighted mixture of deltas.

[Raw trajectories and worker allocations](pretrain12_round_tokens.jsonl)

## Reproduction

Use the [extended FineWeb-Edu data](PRETRAIN12.md#reproduction).

```bash
python n2n_vs_relora/pretrain12_round_tokens.py \
  --data-dir /path/to/extended-data --output-dir /path/to/results --parallel 4
```
