# Gradient noise estimates after 2,560 updates

This measures the eight final checkpoints from [the 12M run](../../../LONG12.md). Each model sees the same 524,288 previously unused training targets starting at offset 10,485,760. We shuffle intact 128-target sequences with seed 919, partition into four disjoint groups and compute 64 FP32 gradients of 2,048 targets per group. No parameter updates, clipping or weight decay enter the estimates.

Full uses all parameters. Rotate uses blocks 3 and 4 (zero-based next pair for stage 41), all vectors and embeddings. Fixed-A trains dense embeddings and B factors with frozen A. ReLoRA adapts all matrices. Both adapter methods start from merged weights, sampling fresh A per group with seeds 1100–1103. At zero B, the gradient of trainable A is zero. These measurements describe restart, not the middle of a cycle.

For K = 64, let S be mean squared gradient norm and L the squared norm of the average gradient. Estimate signal as (K L − S)/(K − 1) and noise as 2048 K (S − L)/(K − 1). The table divides summed noise by summed signal within each column. A larger estimate suggests more room for parallel batching before diminishing returns. Raw gradient scales depend on parameterization and progress. This is not a measured AdamW scaling limit or a guarantee of distributed throughput. Documents may span several sequences.

| Method | Seed 17 | Seed 42 | Pooled tokens | Pooled / 4096 |
|---|---:|---:|---:|---:|
| continuous | 81,273 | 81,547 | 81,414 | 19.88 |
| fixed | 45,077 | 50,263 | 47,524 | 11.60 |
| rotate | 48,524 | 59,044 | 53,478 | 13.06 |
| relora | 35,234 | 38,780 | 37,007 | 9.03 |

Both seeds rank Full first, then Rotate, Fixed-A and ReLoRA. Rotate has the largest estimate among partial updates. Fixed-A achieved the lowest validation perplexity at the original batch. The two objectives favor different methods. Reproduce with `python cbs12.py > cbs12.jsonl` followed by `python cbs12_summary.py`. See [group records](cbs12.jsonl).
