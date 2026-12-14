# Rejecting versus downweighting stale gradients

Run `python stale_compare.py` from bench/scaling to regenerate [the trajectories](stale_compare.csv). This reuses the [smoke test](ASYNC.md) E/F schedule with model and data seeds 0, 1 and 2. Each pair shares initial weights, input order, contribution sizes and snapshot lags. The network trace is identical across seeds.

Tiny 1.318M, dense NVFP4, EF off. Each of 48 updates processes 4,096 tokens. The smaller or equal contribution is fresh. The other uses lag 0–7. Multiply token weights by the policy factor and renormalize before clipping. Keep uses factor 1, decay uses 1/(1+lag), cut rejects lag above 2 and discard rejects all positive lag. Accepted tokens count nonzero weights before normalization.

This measures validation CE at equal processed tokens and updates. Rejected tokens are never replaced. A production server waiting for 4,096 accepted tokens would take more arrivals per update under rejection. This replay cannot estimate that latency or separate the effect of smaller batches from the effect of removing stale gradients.

## Step 48 results

| Policy | Accepted tokens | Accepted % | Seed 0 | Seed 1 | Seed 2 | Mean CE |
|---|---:|---:|---:|---:|---:|---:|
| decay | 196,608 | 100.0% | 6.8595 | 6.8976 | 6.9010 | 6.8860 |
| cut | 129,792 | 66.0% | 6.8771 | 6.9055 | 6.9175 | 6.9000 |
| keep | 196,608 | 100.0% | 6.8851 | 6.9269 | 6.9199 | 6.9106 |
| discard | 87,296 | 44.4% | 6.8960 | 6.9331 | 6.9325 | 6.9206 |

Decay had the lowest final CE in all three seeds. Test it against cut with replenishment and independent arrival traces before choosing a deployment policy.
