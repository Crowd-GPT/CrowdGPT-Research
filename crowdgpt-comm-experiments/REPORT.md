# Fixed-A Communication Experiments

The experiments ran on one RTX 3060. Network tests used real TCP transfers over isolated Docker bridges. Netem capped each worker’s egress and the server’s shared 100 Mbit/s egress. Byte counts refer to application payloads and exclude packet headers.

- For both seeds, DiLoCo reached a 0.08-nat validation loss reduction in 6 rounds with 64 local steps and 2 rounds with 256 local steps. The 256-step schedule processed 33% more tokens and uploaded about 67% fewer bytes.
- Under identical 8-bit block settings, Int8 gave the lowest delta error and E5M2 gave the smallest compressed payload. The report also records the validation loss change after one round for all three formats.

## 1. Docker network measurements

Each worker uploaded 7,308,288 bytes and downloaded 7,308,288 bytes. The server began downloads after all workers finished uploading. Timing captured upload acknowledgment and download completion.

| Workers | Upload (Mbit/s) | Target RTT (ms) | Runs | Median slowest upload (s) | Median round (s) | Round range (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10 | 20 | 3 | 6.14 | 6.83 | 6.83–6.83 |
| 1 | 10 | 100 | 3 | 6.44 | 7.71 | 7.71–7.71 |
| 1 | 100 | 20 | 3 | 0.70 | 1.38 | 1.38–1.39 |
| 2 | 10 | 20 | 3 | 6.14 | 7.44 | 7.43–7.48 |
| 2 | 10 | 100 | 3 | 6.44 | 8.35 | 8.32–8.35 |
| 2 | 100 | 20 | 3 | 0.70 | 1.98 | 1.98–1.98 |
| 4 | 10 | 20 | 3 | 6.14 | 8.63 | 8.63–8.63 |
| 4 | 10 | 100 | 3 | 6.44 | 9.24 | 9.24–9.24 |
| 4 | 100 | 20 | 3 | 0.70 | 3.18 | 3.18–3.19 |

The next test capped the server’s shared ingress. Each worker had a 100 Mbit/s egress cap and a 20 ms target RTT.

| Workers | Shared server ingress (Mbit/s) | Runs | Median slowest upload (s) | Median round (s) |
|---:|---:|---:|---:|---:|
| 2 | 10 | 2 | 12.25 | 13.52 |
| 2 | 100 | 2 | 1.29 | 2.57 |
| 4 | 10 | 2 | 24.47 | 26.95 |
| 4 | 100 | 2 | 2.49 | 4.97 |

The synthetic E8-size transfer used a 114.71 MiB upload and a 243 MiB download. Each condition ran once with one worker, a 20 ms target RTT, and a 100 Mbit/s download cap.

| Upload cap (Mbit/s) | Upload (s) | Download phase (s) | Total (s) |
|---:|---:|---:|---:|
| 10 | 101.03 | 22.42 | 123.45 |
| 100 | 10.56 | 22.36 | 32.91 |

The projected 7B SK2/Q4 payload was tested as a 1.34 GiB synthetic upload. It took 126.08 seconds at 100 Mbit/s and a 20 ms target RTT. This measurement covers the upload only.

## 2. Training with Docker and NVIDIA MPS

Two GPU workers ran 64 local steps and sent FP32 deltas to the server, which returned their arithmetic mean. The workers loaded a pre-mounted checkpoint. We compared the received hashes and validation losses.

| Upload cap (Mbit/s) | Round | Aggregate hash match | Validation loss | Slowest worker compute (s) | Slowest worker sync (s) |
|---:|---:|:---:|---:|---:|---:|
| 10 | 1 | Yes | 5.05602 | 4.45 | 7.70 |
| 10 | 2 | Yes | 5.03913 | 3.50 | 7.66 |
| 100 | 1 | Yes | 5.05602 | 4.38 | 2.38 |
| 100 | 2 | Yes | 5.03913 | 3.89 | 2.22 |

## 3. Synchronization intervals and validation loss

The single-GPU sequential simulation used seeds 17 and 42, a shared rank-8 A, and the same data order per seed. Each worker processed 2,048 tokens per step, with a combined budget of 2,097,152 tokens. The first target was a 0.02-nat reduction from each seed’s starting loss. We evaluated the synchronous and 4-local-step runs every 16 steps and the other runs at round boundaries. All runs used the same learning rate after a four-step warmup. The local runs averaged both worker deltas as in FedAvg. The DiLoCo runs added server-side Nesterov momentum. Positive Δ denotes a reduction in validation loss from the starting point.

| Method | Local steps | Final Δ, seeds 17/42 | Rounds to target, seeds 17/42 | Upload to target (MB), seeds 17/42 | Mean upload (B/token) |
|---|---:|---:|---:|---:|---:|
| sync | 1 | +0.1179 / +0.1123 | 48 / 48 | 701.6 / 701.6 | 3568.5 |
| local | 4 | +0.0928 / +0.0880 | 16 / 20 | 233.9 / 292.3 | 892.1 |
| local | 16 | +0.0928 / +0.0881 | 4 / 4 | 58.5 / 58.5 | 223.0 |
| local | 64 | +0.0929 / +0.0881 | 1 / 1 | 14.6 / 14.6 | 55.8 |
| local | 256 | +0.0929 / +0.0881 | 1 / 1 | 14.6 / 14.6 | 13.9 |
| diloco | 64 | +0.1055 / +0.1001 | 2 / 2 | 29.2 / 29.2 | 55.8 |
| diloco | 256 | +0.0906 / +0.0853 | 1 / 1 | 14.6 / 14.6 | 13.9 |

We also checked the larger 0.08-nat loss reduction used in the repository’s SCALING.md.

| Method | Local steps | Rounds to target, seeds 17/42 | Tokens to target, seeds 17/42 | Upload to target (MB), seeds 17/42 |
|---|---:|---:|---:|---:|
| sync | 1 | 256 / 272 | 1,048,576 / 1,114,112 | 3741.8 / 3975.7 |
| local | 4 | 96 / 108 | 1,572,864 / 1,769,472 | 1403.2 / 1578.6 |
| local | 16 | 24 / 27 | 1,572,864 / 1,769,472 | 350.8 / 394.6 |
| local | 64 | 6 / 7 | 1,572,864 / 1,835,008 | 87.7 / 102.3 |
| local | 256 | 2 / 2 | 2,097,152 / 2,097,152 | 29.2 / 29.2 |
| diloco | 64 | 6 / 6 | 1,572,864 / 1,572,864 | 87.7 / 87.7 |
| diloco | 256 | 2 / 2 | 2,097,152 / 2,097,152 | 29.2 / 29.2 |

To estimate communication time for the 0.02-nat target, we multiplied observed round counts by the measured median TCP round time for two workers. The estimate assumes no overlap with computation. A dash marks an unreached target.

| Method | Local steps | 100 Mbit/s (s), seeds 17/42 | 10 Mbit/s (s), seeds 17/42 |
|---|---:|---:|---:|
| sync | 1 | 94.9 / 94.9 | 357.1 / 357.1 |
| local | 4 | 31.6 / 39.5 | 119.0 / 148.8 |
| local | 16 | 7.9 / 7.9 | 29.8 / 29.8 |
| local | 64 | 2.0 / 2.0 | 7.4 / 7.4 |
| local | 256 | 2.0 / 2.0 | 7.4 / 7.4 |
| diloco | 64 | 4.0 / 4.0 | 14.9 / 14.9 |
| diloco | 256 | 2.0 / 2.0 | 7.4 / 7.4 |

## 4. Compression of training deltas

For each local training condition, we compressed the first worker’s delta from the first round. Int8 stored one FP16 scale per 256-value block and used Zstd level 3. This test measured payload size and reconstruction error.

| Samples | FP32 (MB) | Median BF16+Zstd (MB) | Median Int8+Zstd (MB) | Median Int8 relative L2 error |
|---:|---:|---:|---:|---:|
| 12 | 7.308 | 2.857 | 1.755 | 0.58% |

A TCP test replayed the payload sizes from seed 17’s 64-local-step delta. We measured per-worker uploads with two workers at a 20 ms target RTT and ran each condition twice.

| Codec | Upload per worker (MB) | Upload cap (Mbit/s) | Median slowest upload (s) |
|---|---:|---:|---:|
| bf16_zstd | 2.856 | 10 | 2.42 |
| bf16_zstd | 2.856 | 100 | 0.32 |
| fp32 | 7.308 | 10 | 6.14 |
| fp32 | 7.308 | 100 | 0.70 |
| int8_zstd | 1.756 | 10 | 1.50 |
| int8_zstd | 1.756 | 100 | 0.23 |

## 5. FP8 E4M3, FP8 E5M2, and Int8 without Docker

The three formats used identical 256-value blocks, BF16 scales, and Zstd level 3 on the saved first-round deltas from both seeds. The FP8 variants were E4M3FN and E5M2. Payload sizes include the scale headers.

| Format | Samples | Median Zstd payload (MB) | Median relative L2 error | Worst relative L2 error |
|---|---:|---:|---:|---:|
| e4m3 | 12 | 1.498 | 2.62% | 2.63% |
| e5m2 | 12 | 1.271 | 5.23% | 5.25% |
| int8 | 12 | 1.755 | 0.58% | 0.63% |

Each format encoded and decoded the same two worker deltas before averaging. Each worker ran 64 local steps. ΔCE is the validation cross-entropy change from the corresponding FP32 aggregation after one round.

| Format | Seed 17 ΔCE | Seed 42 ΔCE |
|---|---:|---:|
| e4m3 | +0.000032 | -0.000004 |
| e5m2 | +0.000042 | -0.000023 |
| int8 | +0.000029 | +0.000034 |

## 6. Work allocation for workers with different speeds

We divided the same token budget into different worker assignments on one GPU, trained for one round, and weighted each delta by its token count. For the timing model, the fast worker ran at 16 steps/s and the slow worker ran at 8 or 4 steps/s. The compute times are modeled. The validation losses were measured from training.

| Fast-to-slow speed ratio | Step allocation | Compute time with equal allocation (s) | Compute time with adaptive allocation (s) | Seed 17 CE | Seed 42 CE |
|---|---:|---:|---:|---:|---:|
| 1:1 | 64+64 | 4.00 | 4.00 | 5.05554 | 5.04636 |
| 2:1 | 85+43 | 8.00 | 5.38 | 5.05429 | 5.04506 |
| 4:1 | 102+26 | 16.00 | 6.50 | 5.05090 | 5.04186 |

## Raw data and reproduction

Run `python3 summarize.py` from this directory to regenerate the report from the included JSONL measurements. To rerun training, place the FineWeb-Edu shard referenced by [prepare.py](../n2n_vs_relora/prepare.py) here as `data.parquet`. The runner uses the repository tokenizer and generates the token binaries and initial checkpoints. On the original host these inputs and the saved tensor deltas are available in `/root/crowdgpt-comm-experiments/`. Set `PYTHON` to the Python interpreter with the benchmark dependencies when invoking the shell runners.

- `network-small.jsonl`, `network-e8.jsonl`, `network-shared.jsonl`, `network-7b.jsonl`, `network-codec.jsonl`, `docker-training.jsonl`, `learning.jsonl`, `codec.jsonl`, `codec-compare.jsonl`, `offline-round-probe.jsonl`
- `prepare_inputs.py` uses the repository tokenizer and the FineWeb-Edu shard verified against the repository’s SHA-256 digest. Regenerating the Fixed-A checkpoints on the RTX 3060 yielded final validation losses of 5.07786 and 5.06652 for seeds 17 and 42, respectively. See `checkpoint-sha256.txt` for the checkpoint digests.
- Experiment scripts are `network_bench.py`, `run_docker_training.sh`, `learning_bench.py`, `codec_bench.py`, and `codec_transport.py`.
- Run `codec_compare.py` and `offline_round_probe.py` directly on the host.
- `docker-mps-clients.log` records both workers connected to the MPS server. Each worker detected 14 streaming multiprocessors.
- The E8 and projected 7B transfer tests used synthetic payloads. All training ran on a single GPU and all measured TCP traffic stayed on the host.
- The training sweep used two workers. The 1–32-worker scaling exponents and replay across heterogeneous hardware in PLAN.md remain untested.
