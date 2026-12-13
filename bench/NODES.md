# Scaling a fixed 4,096-token update

The server has 2 Gbps in each direction. Each synchronous worker uploads 376,100 bytes (50% sparse NVFP4 with local error feedback) and receives 741,172 bytes (dense NVFP4 delta). At 192 updates, server traffic totals 214.52 MB times the worker count. The server uses Muon for hidden matrices and AdamW elsewhere.

## Projected throughput in tokens per second

| Workers | 10 Mbps | 100 Mbps | 1 Gbps |
|---:|---:|---:|---:|
| 1 | 1781 | 8969 | 15037 |
| 2 | 1990 | 14664 | 30607 |
| 3 | 1986 | 15573 | 35028 |
| 4 | 1990 | 16796 | 43137 |
| 6 | 1989 | 16993 | 43748 |
| 8 | 1998 | 17306 | 43828 |
| 12 | 1999 | 17320 | 35980 |
| 16 | 1988 | 17293 | 31198 |

Client rates label the columns. Each value divides 786,432 tokens by the mean projected duration of 30 synthetic runs. Each round pays the slowest worker's compute plus round-trip cost, including 20 ms latency and equal server bandwidth shares. Transfers are sequential per worker. Codec, server processing, initialization and evaluation are excluded. This is a star topology.

Worker rates repeat 40, 30 and 10 thousand tokens/s. Section 8's burst model slows one worker per resource every 16 rounds regardless of node count. This penalizes the remote single-worker reference especially heavily. A steady local 40k tokens/s worker would take 19.66 seconds for compute alone. At 1 Gbps the eight-worker projection of 17.94 seconds leaves only 1.72 seconds for extra overhead before losing that advantage.

Each worker gets one 256-token sequence. EMA assigns each remaining sequence to the worker with the earliest predicted finish after adding it. At 16 workers no scheduling freedom remains. At 1 Gbps, server serialization alone grows from 35.75 ms at eight workers to 71.51 ms at sixteen. At 100 Mbps, four workers took 46.82 seconds versus 51.55 with fixed allocation. Eight workers took 45.44 seconds. Differences within the plateau should not determine deployment size.

[Timing data](nodes.txt) include fixed and EMA totals and an illustrative 144-step budget. [Training logs](nodes-ce.txt) give seed, optimizer, global sequence count, worker count, retained blocks per 16 and validation CE every 24 updates. Training uses the 100 Mbps EMA schedules on one GPU with current snapshots. Other link rates have timing projections only.

## Two-seed mean validation results

| Workers | CE at 144 | CE at 192 | First checkpoint at CE ≤ 6.2 | Projected seconds at 100 Mbps |
|---:|---:|---:|---:|---:|
| 1 | 6.1669 | 6.0171 | 144 | 65.502 |
| 4 | 6.1547 | 6.0094 | 144 | 35.269 |
| 8 | 6.1496 | 6.0036 | 144 | 34.254 |
| 16 | 6.1441 | 6.0018 | 144 | 34.225 |
