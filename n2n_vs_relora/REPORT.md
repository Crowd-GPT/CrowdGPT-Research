# FineWeb-Edu pilot results

Validation cross entropy in nats per token. Means across seeds 17 and 42. PPL is exp(mean loss). Times exclude evaluation, growth, merges, gradient probes and saving. CBS columns show individual gradient noise estimates in tokens.

| Method | Stage | Merged params | Trained | Loss | PPL | Seconds | CBS 17 | CBS 42 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| grow | 1 | 1,005,056 | 1,005,056 | 6.28483 | 536.37 | 3.11 | 6447 | 3349 |
| grow | 2 | 1,991,936 | 992,512 | 6.23815 | 511.91 | 3.35 | 2437 | 2639 |
| grow | 3 | 3,011,712 | 1,029,248 | 6.21328 | 499.34 | 3.32 | 4897 | 4109 |
| grow | 4 | 3,998,592 | 1,000,320 | 6.19656 | 491.05 | 3.40 | 2136 | 3072 |
| relora | 1 | 3,998,592 | 3,998,592 | 6.16240 | 474.56 | 2.92 | 4061 | 2698 |
| relora | 2 | 3,998,592 | 942,976 | 6.12338 | 456.41 | 4.84 | 3235 | 1863 |
| relora | 3 | 3,998,592 | 942,976 | 6.09991 | 445.82 | 4.85 | 1954 | 2136 |
| relora | 4 | 3,998,592 | 942,976 | 6.08223 | 438.01 | 4.80 | 2010 | 2087 |

## Stage four batch sweep

| Method | Tokens per step | Steps | Start | End | Loss reduction |
|---|---:|---:|---:|---:|---:|
| grow | 512 | 512 | 6.24352 | 6.23779 | 0.00573 |
| grow | 2048 | 128 | 6.24352 | 6.23918 | 0.00434 |
| grow | 8192 | 32 | 6.24352 | 6.24169 | 0.00183 |
| grow | 16384 | 16 | 6.24352 | 6.24252 | 0.00100 |
| relora | 512 | 512 | 6.09475 | 6.08781 | 0.00695 |
| relora | 2048 | 128 | 6.09475 | 6.08982 | 0.00493 |
| relora | 8192 | 32 | 6.09475 | 6.09337 | 0.00138 |
| relora | 16384 | 16 | 6.09475 | 6.09478 | -0.00002 |

Maximum absolute change in validation loss immediately after growth across six transitions was 4.77e-07.

## Interpretation

The 4M ReLoRA recipe finished with 10.8% lower perplexity. Its lead was already 0.1224 nats after dense warm-up and shrank to 0.1143. Over stages two through four, growth reduced loss by 0.0883 and ReLoRA by 0.0802. The different starting losses and frozen embedding quality confound any claim about which update rule learns better. Both seeds favored the 4M recipe at the end.

Growth used about 13.2 seconds of training versus 17.4 for ReLoRA, roughly 24% less on this implementation. It caps trainable parameters near 1M throughout and preserves previous matrices, but cannot revise old attention or embedding matrices. ReLoRA can update attention and FFN projections repeatedly and returns to a dense 4M checkpoint after merging. It requires a larger initial optimizer and additional factor operations during adapter training. Timing on these tiny networks is sensitive to kernel launch overhead.

The final gradient noise proxies are roughly 2.1–3.1k tokens for growth and 2.0–2.1k for ReLoRA. At equal tokens, 512 gave the largest improvement in both sweeps. Improvements fell sharply at 8192 and above. This single-seed sweep cannot establish a precise critical batch or time-to-target optimum. Near-zero changes at 16384 should be treated as inconclusive.

These are short runs on one shard with two initializations and a shared validation prefix. A useful control would replace growth with repeated adapters on the same 1M warm-up checkpoint. A separate 4M dense baseline would quantify the cost of freezing. For a stronger batch estimate, tune LR at each batch and measure steps and wall time to a shared loss reduction over several seeds.

See [protocol and checkpoint usage](README.md), [stage records](results.jsonl) and [batch records](batches.jsonl).
