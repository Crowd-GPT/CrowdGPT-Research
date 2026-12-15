# Global batch scaling

See [stale gradient policies](STALE.md) for paired rejection and decay results.
See the [asynchronous training smoke test and roadmap](ASYNC.md) for variable contributions and delayed gradients.
See the [gradient error feedback experiment](EF_ABLATION.md) for paired FP8 and NVFP4 results.

Run from this directory. With the FineWeb-Edu parquet in the parent README, regenerate train.npy and val.npy using fineweb_prepare.py, then run python train_scaling.py and python analyze.py. The training script overwrites trace.csv.

Each seed (0, 1) uses the same initial weights and 3,072 shuffled 256-token windows across configurations. Each subsequent epoch reshuffles this subset. Validation uses 768 separate windows. We evaluate the decoded worker model every 12 updates and every 65,536 tokens through epoch one. No optimizer reset between epochs. Fixed 4096, linear 4096N and capped min(4096N,32768) share runs where identical. Each logical worker takes an equal share on the latest snapshot. Muon 0.02 and AdamW 0.001, clip 1, sparse NVFP4 top 8/16 upload with feedback and dense NVFP4 delta download follow edu_lag.py. No LR tuning.

trace.csv contains individual trials. serial_s measures cumulative synchronized training time including simulated workers in sequence, GPU codec and optimizer, excluding validation, setup and network. First-use costs are included. Hardware is one RTX 3060. curves.csv and summary.csv use arithmetic means. Target times are the first observed crossings of mean CE. Blank means no observed crossing or no checkpoint in budget. CE at time uses the latest available checkpoint through 192 steps.

Projected seconds assume a remote server even for N=1, homogeneous 40k tokens/s per worker, per-client 10/100/1000 Mbps capped at 2000/N Mbps, 20ms per update and sequential transfer of 1,117,272 bytes per worker per step. No overlap, codec, server, jitter or validation cost in projections. These times are independent of serial_s. Nominal training TFLOPs use 6P per token with P=1,317,632. Server MB counts both directions. Neither FLOPs nor network times are hardware measurements.

## Periodic residual flush

Run python flush.py and python analyze_flush.py after the scaling sweep. Four workers, 4096 tokens/update, identical data, seeds and optimizer. On steps divisible by 24 or 48, add all post-quantization FP32 residuals to the current aggregate before clipping and clear local buffers. This assumes reliable delivery. The sparse packet is still sent. Extra traffic is 5.270528 MB per worker per flush, piggybacked in the same round without extra latency. The comparison does not test malicious nodes. A flush creates a known empty starting state for compliant workers only. The server cannot verify deletion of remote state.
