# Global batch size for communication efficiency

These are analytical projections for dense models. The [CSV](batch_scale.csv) covers 1B, 3B, 7B and 32B parameters, sustained worker rates of 25–200 TFLOP/s and symmetric 10–1,000 Mbps clients. Run python batch_scale.py to regenerate it.

Each worker holds a replica and accumulates gradients locally. Training costs an assumed 6P FLOPs per token for P parameters. With N balanced workers sustaining R FLOP/s each, global batch B tokens takes C = 6PB/(NR) seconds of compute. Sequential transfer phases take T = 0.020 + 8Pb/(10^6 min(client Mbps, 2000/N)) seconds. The server shares 2 Gbps in each direction. Round-trip bytes per parameter b are 1,117,272/1,317,632 for half-block NVFP4 uploads plus dense NVFP4 downloads, approximately 1.125 for dense NVFP4 and 4 for BF16. Sparse traffic extrapolates the pilot's packet sizes.

Efficiency E = C/(C+T) measures throughput relative to ideal aggregate compute. Minimum B = ceil(E/(1-E) × TNR/(6P)). At fixed R the payload and compute both scale with P, leaving only a small latency correction. Faster workers require proportionally more tokens. Above the server saturation point the required batch grows quadratically in N.

## Sparse uploads at 100 Mbps and 100 sustained TFLOP/s per worker

Rounded minimum global tokens in millions use the 1B case. All four sizes give nearly identical results.

| Workers | 80% | 90% | Efficiency at 64M |
|---:|---:|---:|---:|
| 4 | 18.1 | 40.7 | 93.4% |
| 8 | 36.2 | 81.4 | 87.6% |
| 16 | 72.4 | 162.9 | 78.0% |
| 32 | 231.6 | 521.1 | 52.5% |
| 64 | 926.3 | 2084.1 | 21.7% |

At 64M, 34 workers minimize modeled step time (about 228 s for 1B), while 14 is the largest count at 80% efficiency. These objectives differ. No critical batch limit, convergence penalty, stragglers, overlap, codec cost, optimizer time, memory constraints or intra-worker sharding costs are modeled. Each worker may require multiple devices.
