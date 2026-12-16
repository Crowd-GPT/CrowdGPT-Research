# Long-run 12M pretraining comparisons

## Data and measurement

Use the FineWeb-Edu parquet shard pinned by [prepare.py](prepare.py) and the existing [4,096-token tokenizer](tokenizer.json). Pack document rows 256 through 65,535 in order as little-endian uint16 token IDs, appending EOS 0 after every document. This training file contains 92,700,080 tokens, has SHA-256 `984bdfd28a11a805ad5c930c1edefdee2ccacb29bbe8c56fd875d8caa50c6be1`, and starts with the exact training stream used for the [earlier paired comparisons](INDEPENDENT12.md). Reuse held-out rows 0 through 255 and their existing packed stream with SHA-256 `845a62ce8fb0386b7e7afc64ba4e3b2ff801dbac7b64e11ddebde20428123b3c`.

Each condition starts from random initialization with seeds 17 and 42 and trains on the first 67,108,864 targets. Loss is validation cross-entropy over 65,536 held-out targets. Four logical workers run on one RTX 4090, with BF16 compute and FP32 master parameters and uploads. Communication measurements count logical upload payloads.

## Synchronous rank-4 versus full dense

Compare permanent rank-4 A, rank-4 A with periodic merging and replacement, and full dense. Both rank-4 arms start with the same effective weights, train tied token embeddings and positional embeddings densely, and sample the same initial A. Rank 4 was the strongest synchronous adapter in the earlier short comparison. Every arm makes one global AdamW update per round and sees the same 32,768 training targets. Each run has 2,048 rounds, a peak LR of 0.003 and the same cosine schedule with a four-round warmup. The refresh arm merges BA, replaces A, zeros B and clears B's optimizer state every 32 rounds. Validation runs every four rounds.

| Training targets | Round | Fixed rank-4 A | Rank-4 merge and refresh | Full dense |
|---:|---:|---:|---:|---:|
| 4,194,304 | 128 | 5.4764 | 5.5099 | 6.2730 |
| 8,388,608 | 256 | 5.1022 | 5.1047 | 5.9057 |
| 16,777,216 | 512 | 4.8076 | 4.8325 | 5.5089 |
| 33,554,432 | 1,024 | 4.5951 | 4.6034 | 5.1728 |
| 50,331,648 | 1,536 | 4.4504 | 4.4605 | 4.9135 |
| 67,108,864 | 2,048 | **4.4128** | 4.4214 | 4.8030 |

Full dense briefly regained the lead on the two-seed mean at rounds 28 and 36. It last led the permanent-A arm at round 52 (1,703,936 targets) and the merge arm at round 56 (1,835,008 targets). After those points it remained behind through the budget and finished behind both rank-4 arms in each seed. Its final losses were 4.9859 and 4.6200, compared with 4.4081 and 4.4175 for permanent A and 4.4190 and 4.4239 for merge and refresh. CE 4.50 was first observed at rounds 1,276 and 1,364 in the rank-4 arms. Full dense had yet to reach 4.50 by round 2,048. [Per-round synchronous log](pretrain12_long_rank.jsonl)

### Full-dense learning-rate check

The full-dense check changes peak learning rate from 0.003 to 0.001 with the same model, four workers, 32,768 targets per round, warmup duration and cosine decay. The prior full-dense synchronous calibration selected 0.001, and the shared-LR long arm showed considerable seed spread. The rank-4 reference trajectories retain their 0.003 learning rate.

| Training targets | Fixed rank-4 A | Rank-4 merge and refresh | Full dense at 0.001 |
|---:|---:|---:|---:|
| 4,194,304 | 5.4764 | 5.5099 | 6.1287 |
| 16,777,216 | 4.8076 | 4.8325 | 5.3841 |
| 33,554,432 | 4.5951 | 4.6034 | 4.7387 |
| 50,331,648 | 4.4504 | 4.4605 | 4.3982 |
| 67,108,864 | 4.4128 | 4.4214 | **4.2798** |

| Rank-4 comparison | Mean lead from round | Training targets | Seed-17 persistent lead | Seed-42 persistent lead |
|---|---:|---:|---:|---:|
| Permanent A | 1,360 | 44,564,480 | 46,792,704 | 41,811,968 |
| Merge and refresh | 1,320 | 43,253,760 | 45,350,912 | 41,156,608 |

A persistent lead begins at the first sampled checkpoint from which full dense stays below the rank-4 validation loss through the endpoint. At 0.001 full dense finished at 4.2943 and 4.2652 in the individual seeds. Its mean reached CE 4.50 at round 1,324, after the permanent-A arm and before the merge arm. [Per-round learning-rate check](pretrain12_long_rank_lr.jsonl)

## Full-dense DiLoCo versus synchronous AdamW

Both full-dense arms use 131,072 targets per round and 512 rounds. DiLoCo takes 16 local steps of 2,048 targets per worker and one Nesterov outer update per round. Synchronous AdamW accumulates gradients across the same global batch and takes one update per round. The methods share peak LR 0.001, a four-round warmup and the same cosine schedule. Validation runs every four rounds.

| Training targets | Round | DiLoCo | Synchronous AdamW |
|---:|---:|---:|---:|
| 4,194,304 | 32 | 6.1560 | 6.9225 |
| 8,388,608 | 64 | 5.9656 | 6.4550 |
| 16,777,216 | 128 | 5.6273 | 5.9818 |
| 33,554,432 | 256 | 5.2278 | 5.6499 |
| 50,331,648 | 384 | 4.9633 | 5.4222 |
| 67,108,864 | 512 | **4.9130** | 5.3240 |

DiLoCo had lower CE at every sampled round after initialization in both seeds. It reached CE 5.50 at round 160, versus 332 for synchronous AdamW. It reached CE 5.00 at round 352. The matched synchronous run ended above 5.00. At the final round, DiLoCo scored 4.9515 and 4.8746 in individual seeds, compared with 5.3779 and 5.2701 for synchronous AdamW. Each method uploads the same number of FP32 entries per worker per round. [Per-round full-dense method log](pretrain12_long_dense.jsonl)

The synchronous smaller-batch learning-rate check above reached CE 5.00 after 768 rounds and 25,165,824 targets. DiLoCo reached that threshold with fewer rounds and 46,137,344 targets. By 67,108,864 targets the smaller-batch synchronous run had made four times as many global updates as the synchronous arm in this method comparison.

![Mean validation loss and paired loss gaps for both long comparisons](long_comparisons12.png)

## Related random-backbone pretraining

LottaLoRA also starts from random Transformer weights on a next-token task. It freezes the random scaffold and learns both LoRA factors and a scalar scaffold weight per layer. Its rank-8 experiments report higher final training loss than same-size full training at all five WikiText-103 scales. In the largest row, which the paper labels 900M and lists as 1.21B total parameters, the losses are 3.950 and 3.156. The reported 0.31% counts only Transformer-internal weights. The 53.25M tied embedding weights are separate from the 3.62M trainable internal weights. These are training losses on a different architecture and corpus. [LottaLoRA method and Transformer measurements](https://arxiv.org/html/2604.08749v1#A1)

The paper's scaffold resampling ablation replaces the random backbone itself on MNIST. The merge-and-refresh arm above incorporates the existing update into the backbone before it resamples the projection basis, so replacement preserves the effective weights at that boundary. [LottaLoRA scaffold resampling](https://arxiv.org/html/2604.08749v1#S5.SS3)

## Reproduction

The runner completes the synchronous rank comparison before it starts the full-dense method comparison.

```bash
python n2n_vs_relora/pretrain12_long.py \
  --data-dir /path/to/long-data --output-dir /path/to/results --parallel 4
python n2n_vs_relora/pretrain12_long.py --phase dense-lr-check \
  --data-dir /path/to/long-data --output-dir /path/to/results --parallel 2
```
