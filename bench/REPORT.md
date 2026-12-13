# CrowdGPT distributed training experiments

**Technical report · 13 December 2026 · 1.32M-parameter pilot**

## Executive summary

For a bandwidth-constrained follow-up, start with **4,096 tokens per update, Muon with AdamW on embeddings and vectors, and 50% block retention on NVFP4 gradient uploads**. Keep a dense NVFP4 weight-delta download. Test this against dense NVFP4 and an FP8 reference on real links before deployment.

- **Quality per byte.** With current weights, the 4,096-token, 50% retention configuration reached validation cross-entropy (CE) ≤ 6.2 at the first qualifying checkpoint after 160.89 MB per worker. Dense 2,048-token training took 284.61 MB. The combined change saved 43.5%. Increasing the batch alone saved 25%.
- **Delayed workers.** With model ages of 0, 2 and 6 updates, inverse-age weighting gave Muon CE 6.0627, compared with 6.0784 for accepting everything and 6.1460 for discarding every late contribution. Shifting more work to the current worker reduced CE to 6.0149 at fixed ages.
- **Scheduling.** Under synthetic bursts at 100 Mbps, exponential smoothing took 63.65 seconds and online regression took 63.82 seconds. Use smoothing as the initial baseline. The extra regression machinery has yet to show a consistent advantage.
- **Main uncertainty.** The training tests imposed model age. The timing tests modeled links separately. We have no end-to-end measurement of quality per hour on a heterogeneous cluster.

## 1. Scope and measurement

The model has 1,317,632 parameters, four causal Transformer blocks, width 128, four attention heads, tied input and output embeddings, and no explicit positional embeddings. A custom 4,096-entry BPE tokenizer was trained using the first 2,800 documents of the selected FineWeb-Edu sample. The next 200 documents supplied validation data. Validation covers 768 windows of 256 tokens each. Lower CE is better.

Training ran on one RTX 4090 with simulated workers. The software stack included PyTorch 2.15, torchao 0.18 and tokenizers 0.23.3. The training runs used BF16 mixed precision. In centralized runs, the server retained FP32 master weights. AdamW used a learning rate of 0.001 unless stated otherwise. Muon used 0.02 on hidden matrices with AdamW on the tied embedding and vectors. The learning rates were not independently optimized for every condition.

| Experiment | Training tokens per run | Replication | Evidence |
|---|---:|---|---|
| Local AdamW and model averaging | 3,145,728 | 3 seeds | Trained CE, serial GPU timing |
| Full training-loop timing | 3,145,728 | Seed 0 | Measured serial time, projected parallel time |
| Communication precision | 3,145,728 | 2 seeds | Trained CE after codec round trips |
| Worker departure | 393,216 | 2 seeds, 1 for variable shares | Trained CE and residual norms |
| Sparse uploads and model age | 393,216 or 786,432 | 2 seeds | Trained CE and calculated payloads |
| Scheduling | 192 simulated rounds | 30 random traces or 1 deterministic trace | Synthetic timing only |

A batch count in the raw files denotes **sequences**. B8 means 2,048 tokens when it describes the global batch, or 2,048 tokens **per worker** when it describes a local batch. Tables below specify the unit. MB denotes decimal megabytes. Use comparisons within a table because token budgets, optimizers and synchronization rules vary across experiments.

## 2. Local updates and worker scaling

Each worker ran AdamW locally and retained its optimizer state across weight averages every 16 local steps. The two columns hold different quantities constant. In the local-batch column, increasing worker count reduces the number of local updates per worker at a fixed token budget.

| Workers | CE, 8 sequences per worker | CE, 32 sequences globally | Averaging rounds at local B8 |
|---:|---:|---:|---:|
| 1 | 5.5719 | 5.7955 | 0 |
| 2 | 5.7861 | 5.9025 | 48 |
| 4 | 6.0013 | 6.0013 | 24 |
| 8 | 6.3066 | 6.1138 | 12 |
| 16 | 6.7641 | 6.2685 | 6 |

At four workers, averaging every four steps improved mean CE from 6.0013 to 5.9864 while quadrupling the round count. The tested Nesterov outer update gave 6.2691. At 16 workers, raising the local learning rate to 0.004 improved CE to 6.5997. Neither adjustment closed the gap to single-worker AdamW.

![Worker scaling and compute-based estimates](scale.png)

*Figure 1. Scaling at equal training tokens. The compute-only timing model excludes aggregation. The next section uses the measured training loop.*

## 3. Wall time and server bandwidth

The warm training loop includes averaging and copies, with CUDA synchronization at checkpoints. It excludes validation, initialization and preprocessing. The single-worker times were 5.071 s at B8 and 1.283 s at B32. Multi-worker estimates divide measured serial time by worker count and add serialized upload and download times plus 20 ms per round. They assume balanced compute and no overlap.

| Workers, local B8 | 10 Mbps client | 100 Mbps client | 1 Gbps client |
|---:|---:|---:|---:|
| 2 | 205.87 s | 23.72 s | 5.51 s |
| 4 | 102.87 s | 11.79 s | 3.70 s |
| 8 | 51.45 s | 5.92 s | 2.88 s |
| 16 | 25.74 s | 2.97 s | 2.46 s |

The server has **2 Gbps in each direction**, shared across direct connections. For K workers, the per-worker rate is the smaller of client Mbps and 2,000/K Mbps. Even at 1 Gbps, 16 workers finished the token budget later than single-worker B32. The 8- and 16-worker runs never reached CE 6.1 within the budget. Single-worker B32 reached it in 0.69 s.

![Training progress under alternative server bandwidth assumptions](wall.png)

*Figure 2. Separate sensitivity study with 1 and 10 Gbps server links. The table above uses the stated 2 Gbps server.*

### 64 million tokens per global update

This extrapolation assumes full gradient accumulation, BF16 gradient upload and BF16 weight download. Each worker transfers 5.270528 MB per update. At 100 Mbps per client, estimated step time in seconds is

`(64,000,000 / 3,145,728) × 1.283 / K + 0.020 + 42.164224 / min(100, 2000/K)`.

| Workers | Compute | Communication | Total |
|---:|---:|---:|---:|
| 4 | 6.53 s | 0.44 s | 6.97 s |
| 16 | 1.63 s | 0.44 s | 2.07 s |
| 32 | 0.82 s | 0.69 s | 1.51 s |
| 64 | 0.41 s | 1.37 s | 1.78 s |
| 128 | 0.20 s | 2.72 s | 2.92 s |

Of these sampled points, 32 workers had the shortest projected step. No 64M-token batch was trained. A 1B-parameter model with 100 direct workers would require 400 GB of aggregate BF16 transfers per update, or about 26.7 minutes at the shared server rate with sequential phases. Tree reduction and broadcast remain untested.

## 4. Precision on the wire

Two workers processed 16,384 global tokens per update for 192 updates. Gradients were decoded before aggregation. The server transmitted full weights in this experiment. The table reports final worker CE averaged over two seeds. NVFP4 uses packed four-bit values and an FP8 scale per 16 values, about 4.5 bits per element plus a tensor scale.

| Upload | Download | AdamW CE | Muon CE | Round-trip savings vs BF16 |
|---|---|---:|---:|---:|
| BF16 | BF16 | 5.9942 | 5.5953 | 0% |
| FP8 | BF16 | 6.0026 | 5.6005 | 25.0% |
| NVFP4 | BF16 | 6.0082 | 5.6332 | 35.9% |
| FP8 | FP8 | 6.0028 | 5.6005 | 50.0% |
| NVFP4 | FP8 | 6.0043 | 5.6315 | 60.9% |
| NVFP4 | NVFP4 | 6.0271 | 5.6598 | 71.9% |

All 24 runs completed. FP8 in both directions kept the mean CE gap below 0.01 for both optimizers. Muon was more sensitive to NVFP4 in this test. The following experiments change the download to a delta relative to the last decoded BF16 reference.

## 5. Error feedback and graceful departure

Each worker first scales its gradient by its fraction of global tokens, adds its FP32 residual, and compresses the sum. The next residual equals that sum minus the decoded packet. This order preserves the previous residual when the worker’s token share changes.

The 2,048-token runs started with 4:3:1 sequences. During update 96, the middle worker left and the remaining split became 6:2. A graceful exit replaced its final packet with one corrected FP32 upload. The simulated departure occurred before upload. No keyboard handling, acknowledgment protocol or transport failure was exercised.

| Communication | AdamW CE | Muon CE |
|---|---:|---:|
| BF16 | 6.4090 | 6.1421 |
| FP8 | 6.4104 | 6.1429 |
| NVFP4 without feedback | 6.3998 | 6.1521 |
| NVFP4 with feedback, discard final residual | 6.4112 | 6.1466 |
| NVFP4 with feedback, flush final residual | 6.4114 | 6.1467 |

The departing worker’s residual norm fell to zero in all six flush cases, including two variable-share runs. The fixed-share mean CE difference between flushing and dropping was at most 0.0002 after rounding. With shares changing every 12 steps, the flush runs ended at 6.3683 for AdamW and 6.1477 for Muon. One departure gives little evidence about frequent churn. A final FP32 packet costs 5.27 MB here and 4 GB at 1B parameters.

## 6. Batch size and sparse gradient uploads

Three workers used current weights and a 4:3:1 split. For sparse uploads, each group contains 16 blocks of 128 values. Workers keep the 4 or 8 blocks with the largest squared norms after feedback. The byte count includes padding, one index byte per selected block and scale metadata. All workers download dense NVFP4 deltas.

| Tokens/update | Blocks retained | Steps | MB/worker | AdamW CE | Muon CE |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 100% | 192 | 284.61 | 6.4056 | 6.1477 |
| 4,096 | 100% | 96 | 142.31 | 6.7055 | 6.3557 |
| 4,096 | 100% | 192 | 284.61 | 6.2346 | 5.9804 |
| 4,096 | 50% | 192 | 214.52 | 6.3064 | 6.0085 |
| 4,096 | 25% | 192 | 178.41 | 6.4714 | 6.0612 |

The first two rows use equal tokens. The first and third use equal communication. These comparisons favor different batch sizes. At 50% retention, each worker uploads 376,100 bytes and downloads 741,172 bytes per update. The dense download limits round-trip savings.

### First checkpoint at Muon CE ≤ 6.2

| Tokens/update | Retained | Steps | MB/worker | Link time at 10 Mbps |
|---:|---:|---:|---:|---:|
| 2,048 | 100% | 192 | 284.61 | 231.53 s |
| 4,096 | 100% | 144 | 213.46 | 173.65 s |
| 4,096 | 50% | 144 | 160.89 | 131.59 s |
| 4,096 | 25% | 168 | 156.11 | 128.25 s |

CE was sampled every 24 updates and averaged across seeds before finding the first crossing. The 4.78 MB gap between the two sparse settings is smaller than a checkpoint interval. Link time includes 20 ms per update and excludes training and codec time. AdamW uses a separate target of 6.5 in the budget file.

## 7. Stale gradients and workload allocation

The three workers read snapshots aged 0, 2 and 6 updates, capped by available history. All received every delta. The default split was 8:6:2 sequences. Each run used 4,096 tokens per update and 192 updates. Even discarded gradients consumed compute and upload bandwidth.

| Server policy | AdamW CE | Muon CE |
|---|---:|---:|
| Current weights on all workers | 6.2346 | 5.9804 |
| Accept all ages | 6.6871 | 6.0784 |
| Accept only current gradients | 6.3789 | 6.1460 |
| Accept ages up to 2 | 6.4815 | 6.0713 |
| Remove opposing component | 6.6762 | 6.0763 |
| Inverse-age weighting | 6.3775 | 6.0627 |
| Inverse-age weighting, 50% retention | 6.4224 | 6.0992 |
| Inverse-age weighting, 25% retention | 6.6738 | 6.1781 |

Inverse-age weighting assigns each local mean gradient a coefficient proportional to its token count divided by one plus its age, then normalizes the coefficients to sum to one. Directional projection removes the component of a stale gradient opposing the current gradient when their dot product is negative. The simpler decay rule performed better here. For AdamW, the difference between decay and accepting only current gradients was just 0.0014.

| Sequences at ages 0, 2, 6 | AdamW CE | Muon CE |
|---|---:|---:|
| 6, 5, 5 | 6.5456 | 6.1119 |
| 8, 6, 2 | 6.3775 | 6.0627 |
| 12, 3, 1 | 6.3197 | 6.0149 |

These rows use dense uploads with inverse-age weighting. The last split puts 75% of tokens on the current worker. A real worker may fall behind under the increased load. This test holds age fixed, so the best split remains workload-dependent.

![Validation loss against cumulative per-worker traffic](comm.png)

*Figure 3. Current snapshots in the top row and fixed model ages in the bottom row. Each point represents a 24-update checkpoint.*

## 8. Online scheduling

The scheduling replay assigns 16 sequences among three workers, with at least one per worker. It enumerates feasible integer splits and minimizes the predicted slowest completion. Each worker pays for a dense NVFP4 round trip and 20 ms latency. The synthetic model assumes linear compute cost per sequence, no overlap and no server processing delay.

Two recursive least squares (RLS) predictors per worker forecast compute time per sequence and network time. Each uses an intercept, the last observation and an exponential moving average (EMA). RLS uses a forgetting factor of 0.97. EMA gives the latest observation weight 0.3. Predictions use only previous observations. The oracle knows the next costs and provides a lower bound under these assumptions.

| Scenario | Client Mbps | Fixed 8:6:2 | Last observation | EMA | RLS | Oracle |
|---|---:|---:|---:|---:|---:|---:|
| Periodic switch | 100 | 41.35 | 37.09 | 38.40 | 37.19 | 36.44 |
| Independent noise | 100 | 39.51 | 40.63 | 39.64 | 39.60 | 37.23 |
| Bursts | 10 | 531.71 | 524.31 | 525.85 | 524.61 | 521.46 |
| Bursts | 100 | 69.95 | 64.40 | 63.65 | 63.82 | 59.98 |
| Bursts | 1,000 | 30.46 | 23.69 | 23.56 | 23.53 | 21.03 |

Values are seconds for 192 rounds. The deterministic switch alternates worker rates between (40, 30, 10) and (20, 50, 10) thousand tokens/s every 12 rounds. Random traces add independent compute and network noise. Burst traces also slow a randomly chosen worker for each resource every 16 rounds. Results for random scenarios average 30 paired traces.

At 100 Mbps under bursts, RLS beat EMA on 9 of 30 traces. At 1 Gbps it won 18 of 30. Fixed allocation worked well under independent noise. The earlier deterministic replay also tested near-equal allocation, which took 51.18 s at 100 Mbps versus 37.09 s with last-observation scheduling. The scheduling study did not train the language model.

## 9. Next validation

1. Measure time to the same validation CE with actual heterogeneous workers. Record compute, codec, queue, upload and download times separately. Let model age emerge from the workload.
2. Compare dense FP8, dense NVFP4 and 50% sparse NVFP4 under the same global token budget. Include initial synchronization, reference recovery and graceful exit traffic.
3. Compare EMA and RLS against a logistic deadline predictor and a contextual bandit only after collecting traces with real deadline misses. Logistic regression and LinUCB remain design proposals.
4. Test tree aggregation and broadcast under the 2 Gbps server constraint. Repeat the strongest configurations on more seeds and larger models.

## Appendix. Evidence and interpretation

The [results index](INDEX.md) maps tables to raw logs and methodology notes. All reported CE values describe short runs on a small contiguous data sample. Two-seed differences do not establish statistical significance. No experiment here establishes long-run convergence, robustness to malicious updates or production cluster throughput.

See the [fixed-batch node scaling experiment](NODES.md) for the follow-up to Section 8.

[Large-model batch projections](BATCH.md) include the [parameter sweep](batch_scale.csv).

[GPT-2 and K2 Horizon gradient ZIP experiments](ZIP.md) includes dense, sparse and component results.

[Lossless codec comparison](CODECS.md) covers ZIP, Zstandard, 7z and ZPAQ.

[Reversible transforms before Zstandard](LAYOUT.md) compares sign separation, bit planes, scale differences and index packing.
