# Applying the Fixed-A Communication Results to a 3B Model

With communication as the priority, start with **shared-A rank-8 Fixed-A, frozen embeddings, and blockwise Int8+Zstd**. Compare **64 and 256 local steps** at the same validation-loss target. If training the embedding improves loss enough to justify its upload cost, keep it as a separate comparison. The 12M experiment trained its embeddings, so the frozen-embedding configuration needs its own quality check at 3B.

## Projected upload per worker

For the Fixed-A estimate, use an illustrative 2.97B-parameter model with 28 layers, width 3,072, KV projection width 1,024, gated FFN width 8,192, and a tied 49,152-token embedding. The rank-8 B matrices cover all four attention and three FFN projections. Together with normalization weights, the trainable set contains 6.37M entries with frozen embeddings and 157.36M entries with trainable embeddings. The embedding contributes 150.99M entries.

The Fixed-A rows apply the observed 12M wire sizes of 0.960 byte per entry for Int8 and 0.820 byte per entry for E4M3. Both used 256-value blocks, BF16 scales, and Zstd. The SENECA-X rows scale the report’s analytical 1.008B E8 estimates in proportion to the parameter count and assume the same core-to-Engram proportions and codec behavior. These assumptions are for sizing. The resulting payloads need confirmation on actual 3B updates.

| 3B scenario | Codec | Projected upload | At 10 Mbit/s | At 100 Mbit/s |
|---|---|---:|---:|---:|
| Fixed-A, embeddings frozen | Int8+Zstd | 6.12 MB | 4.89 s | 0.49 s |
| Fixed-A, embeddings frozen | E4M3+Zstd | 5.22 MB | 4.18 s | 0.42 s |
| Fixed-A, embeddings trainable | Int8+Zstd | 151.13 MB | 121 s | 12.09 s |
| Fixed-A, embeddings trainable | E4M3+Zstd | 129.05 MB | 103 s | 10.32 s |
| SENECA-X-style delta | Block Int8+Zstd, scaled from 907 MiB | 2.64 GiB | 37.7 min | 3.77 min |
| SENECA-X-style delta | SK2 + Engram Q4, scaled from 196 MiB | 583 MiB | 8.16 min | 48.9 s |

Times are the upload payload divided by the link rate, before protocol overhead, retries, and shared-server contention. A full BF16 checkpoint for the illustrative model is about 5.94 GB and would take about 7.9 minutes at 100 Mbit/s. Account for the initial checkpoint download separately. For Fixed-A, keep the frozen backbone cached and measure the recurring download of updated trainable tensors independently. Uplink measurements from the 12M run showed that a shared server ingress can dominate even when each worker has its own upload allowance.

## Experiment priorities

1. **Establish a 3B baseline.** Compare frozen and trainable embeddings under the same token budget and validation set. Log actual compressed bytes separately for adapters, normalization weights, and embeddings. The projected Int8 upload is about 25 times larger with the dense embedding enabled, so this choice dominates the wire budget in the illustrative model.
2. **Compare 64 and 256 local steps.** In the 12M test, DiLoCo needed six rounds at 64 steps and two rounds at 256 steps to lower validation loss by 0.08 nats on both seeds. The longer interval reduced upload volume by about 67% and used 33% more tokens. At 3B, compare cumulative uploaded bytes and elapsed time to the same observed validation loss, and record the tokens required.
3. **Use Int8 as the initial codec and E4M3 as the size comparison.** E4M3 compressed to about 15% fewer bytes in the 12M samples. Its median relative L2 delta error was 2.62%, versus 0.58% for Int8. The existing validation test applied one quantized round. Run both codecs across multiple rounds to compare convergence.
4. **Treat worker speed and link speed separately.** Record training throughput and upload throughput for each worker. Compare equal work assignments with speed-adaptive assignments under a fixed global token budget, weighting the aggregate by tokens processed. Include the shared server ingress in the network tests.

## Tied-embedding alternatives

The input lookup and output projection use the same effective embedding E. For an additive residual, use E = E₀ + LR, with L shaped V × r and R shaped r × d. Cache the same E₀ on every worker. Use the same factors on both paths so the embedding stays tied. Initialize the trainable factor to zero when freezing the other factor, which preserves the checkpoint’s initial function.

| Embedding update | Rank | Total projected Int8+Zstd upload per worker | Payload time at 10 Mbit/s |
|---|---:|---:|---:|
| Freeze the embedding | — | 6.12 MB | 4.89 s |
| Freeze left SVD basis L and train R | 32 | 6.21 MB | 4.97 s |
| Freeze left SVD basis L and train R | 64 | 6.30 MB | 5.04 s |
| Freeze left SVD basis L and train R | 128 | 6.49 MB | 5.19 s |
| Freeze right SVD basis R and train L | 32 | 7.63 MB | 6.10 s |
| Freeze right SVD basis R and train L | 64 | 9.14 MB | 7.31 s |
| Freeze right SVD basis R and train L | 128 | 12.16 MB | 9.73 s |
| Train both residual factors | 32 | 7.72 MB | 6.18 s |
| Train both residual factors | 64 | 9.33 MB | 7.46 s |
| Train both residual factors | 128 | 12.54 MB | 10.03 s |
| Train the tied embedding densely | — | 151.13 MB | 120.90 s |

These totals include the Fixed-A attention, FFN, and normalization updates. They reuse the measured 12M Int8 rate as a sizing assumption. The fixed bases must be prepared once from the same checkpoint and shared with all workers. A fixed factor gives the coordinator a common coordinate system in which to average the trainable factor. With both factors trainable, averaging L and R independently generally differs from averaging the resulting LR updates. Use a common basis or aggregate the reconstructed updates and recompress them deliberately.

### Offline checks on the actual 12M checkpoints

We evaluated two seeds without Docker. For checkpoint replacement, we put a truncated SVD of the pretrained tied table into both the input and output paths. For the delta tests, we kept the full checkpoint embedding E₀ and changed only the embedding portion of the saved first-worker delta from a 64-step round. All other parameter updates stayed the same. The delta SVD is an oracle computed from the already formed dense update. It measures what rank-r compression can retain when the basis is allowed to change with each delta.

| Test | Rank | Mean relative L2 reconstruction error | Change in validation CE, seed 17 | Change in validation CE, seed 42 |
|---|---:|---:|---:|---:|
| Replace the checkpoint table with SVD | 64 | 38.01% | +1.18556 | +1.28228 |
| Replace the checkpoint table with SVD | 128 | 30.93% | +0.55807 | +0.61077 |
| Replace the checkpoint table with SVD | 256 | 18.77% | +0.09360 | +0.10037 |
| Freeze the embedding delta | — | 100.00% | +0.01130 | +0.01070 |
| Project delta into the checkpoint left SVD basis | 64 | 85.54% | +0.01211 | +0.01124 |
| Project delta into the checkpoint right SVD basis | 64 | 83.35% | +0.00580 | +0.00580 |
| Project delta into the checkpoint right SVD basis | 128 | 69.62% | +0.00336 | +0.00316 |
| Project delta into a fixed random right basis | 64 | 90.79% | +0.00891 | +0.00847 |
| Compress the realized delta with SVD | 64 | 45.44% | +0.00278 | +0.00284 |
| Compress the realized delta with SVD | 128 | 33.40% | +0.00106 | +0.00115 |

Replacement rows use the unchanged checkpoint as the CE reference. Delta rows use the full dense update as the reference. These are one-round projection checks on 12M. Training directly inside a restricted basis could produce different updates, and 3B validation remains open.

### What to test first at 3B

- Start with the frozen-embedding baseline and compare it with **rank-64 right-basis SVD residuals** and a **rank-64 random-basis control**. The left-basis variant provides a particularly small wire budget if its validation result justifies the more restrictive token-side subspace.
- If the pretrained embedding’s right basis misses important updates, compare a shared right basis learned from a separate set of historical deltas. Prepare it from calibration rounds, freeze it during the comparison, and evaluate on fresh rounds.
- Keep low-rank **compression of the dense delta** as a separate option if the worker can afford dense embedding training and SVD. It preserves independent local training before compression. Account for factor encoding, basis alignment or reconstruction at aggregation, and any residual kept for error feedback.
- Test **row-sparse embedding deltas with error feedback** if dense embedding updates are needed and low-rank projections lose too much quality. Include row indices and residual memory in the cost. For tied embeddings, output-side gradients can affect rows absent from the input batch, so compare actual update magnitudes instead of selecting rows solely by input occurrence.
- Use **checkpoint replacement by truncated SVD** only as a separate model-compression experiment with a validation gate. An additive residual preserves the initial checkpoint and targets communication.

Raw measurements and code are in [embedding-svd-probe.jsonl](embedding-svd-probe.jsonl) and [embedding_svd_probe.py](embedding_svd_probe.py).

## Sources

- [Fixed-A experiment results](REPORT.md)
- [SENECA-X Technical Report, Figure 8](../CrowdGPT-Research/CrowdGPT_v1.7_v2_SENECA-X_Technical_Report_v3.pdf#page=8)
- [Fixed-A research plan](../CrowdGPT-Research/n2n_vs_relora/PLAN.md)
