# Research handoff

## Evidence so far

* [Growth](../../../REPORT.md), [cold starts](../../../COLD_START.md) and [embedding adapters](../../../WIDTH_REPORT.md) cover the small-model comparisons.
* [12M pilot](../../../PILOT12.md) and [10.49M-target training run](../../../LONG12.md) motivated Fixed-A. [CBS estimates](CBS12.md) and [projection variants](VARIANTS12.md) are gradient proxies.
* [Client simulation](CLIENTS12.md) covers independent projections and same-device replay. Local averaging showed diminishing returns around eight clients in a single round.
* [Synchronous scaling](SCALING.md) measured 584 versus 19.5 mean steps to reduce loss by 0.08 with 1 versus 32 workers. The endpoint exponent was 0.981. This is a single-GPU simulation with no network timing.

## Next experiment (pending)

Start from long12-17-fixed.pt and long12-42-fixed.pt, rank 8, 2048 targets per worker, 1/2/4/8/16/32 workers. Reproduce the synchronous control with shared A, global AdamW and peak LR 0.00005 × sqrt(N). Tune the one-worker baseline independently on a separate prefix. Reserve fresh data for confirmation.

| Method | Local steps per sync | Target minimum doubling exponent |
|---|---:|---:|
| Local SGD | 4 | 0.5 |
| Local SGD | 16 | 0.3 |
| DiLoCo | 64 | 0.2 |
| DiLoCo | 256 | 0.1 |

These are targets, not results. Compare against matched FedAvg. Run multiple rounds and evaluate only aggregated weights at synchronization boundaries. Extend the data stream and choose common loss targets requiring several rounds even at 32 workers. Report unreached targets without extrapolation.

Record trainable counts, loss curves, parallel steps, tokens, bytes, rounds, replay costs and elapsed time separately. Compute each doubling exponent as log2(steps(N)/steps(2N)). Prioritize a minimum of 0.2 across doublings. Validate real network timing and heterogeneous replay before deployment. Keep checkpoint and raw dataset files local as specified in .gitignore.
