# Worker replacement and sparse error feedback in 12M pretraining

All comparisons start the full-dense 12M GPT from random initialization on the same ordered FineWeb-Edu prefix. Four logical worker slots process 32,768 tokens per communication round for 64 rounds and 2,097,152 targets. Seeds 17 and 42 share initialization and data order across policies. Each replacement joins from the current global model and processes the same data allocated to that slot. The work per outer round and the server optimizer state are identical within each method.

| Method | Uploaded update | Server update | Worker error feedback |
|---|---|---|---|
| Sparse gradients | Gradient of 8,192 targets per worker | Global AdamW, peak LR 0.003 | FP32, decay 1.0 |
| SparseLoCo | Endpoint pseudo-gradient after four local AdamW steps | SGD, LR 0.8, no outer momentum | FP32, decay 0.95 |
| CrowdGPT-style | SPK2 endpoint pseudo-gradient after four local AdamW steps | Nesterov SGD, LR 0.7, momentum 0.5 on the trunk and 0 on the tied token table | FP16 with decay 1.0 in the retained-buffer control |

Each local step uses 2,048 tokens and peak LR 0.001. Both local methods start fresh inner AdamW on each round. The server Nesterov state in the CrowdGPT-style arm persists across replacements. Its reset-all policy applies the current client's reset-at-task-start behavior. The simulated server uses synchronous arithmetic averaging of the four accepted updates. [SparseLoCo Algorithm 1](https://arxiv.org/html/2508.15706#S3.SS3)

The SPK2 simulation uses the adjacent CrowdGPT codec's flat 4,096-coordinate chunks, top 1/32 by magnitude, and 2-bit per-chunk quantization with four FP16 centroids and uint16 offsets. The batched Torch implementation uses the same signed Lloyd-Max rule and statistical fallback. Decoded values and packet lengths match the original SPK2 writer and decoder on mixed-sign, single-sign, zero and partial-chunk fixtures. The 12M run uses 221,581,824 logical upload bytes in every arm. Packet transmission, server verification, and real network timings are outside the simulation.

The experiment leaves EF unused during the first four rounds across all arms. After that, a worker send uses the current update plus its decayed residual and stores the difference between that value and the decoded update. Retention carries the buffer forward. Reset-once replaces one worker after round 32. Reset-8 or reset-2 replaces one worker every eight or two completed rounds, cycling through the slots. Reset-all clears all worker buffers before every subsequent round. Validation is measured after every accepted update.

## Results

| Method | EF retained | One reset | One worker every 8 rounds | One worker every 2 rounds | All workers every round |
|---|---:|---:|---:|---:|---:|
| Sparse gradients | 6.9592 | 6.9589 | 6.9508 | 6.8930 | 6.7455 |
| SparseLoCo | 6.5546 | 6.5575 | 6.5587 | 6.6207 | 7.0417 |
| CrowdGPT-style | 6.5387 | 6.5454 | 6.5437 | 6.5793 | 7.0405 |

These are mean final validation cross-entropies across two seeds. One replacement increases final loss by 0.0029 for SparseLoCo and 0.0067 for CrowdGPT-style training. The largest mean penalty in the first eight rounds after that replacement is 0.0049 and 0.0072 respectively. Resetting one worker every two rounds adds 0.0661 and 0.0406. Resetting all workers every round adds 0.4872 and 0.5018, and both methods exhaust 64 rounds above CE 7.00. The retained-buffer controls reach CE 7.00 in 18 and 15 rounds.

The synchronous sparse-gradient arm improves with frequent resets in this configuration. Resetting all workers lowers its final loss by 0.2136 and reduces rounds to CE 7.00 from 58 to 21. The result is specific to the tested density, quantizer, cumulative-gradient EF rule and optimizer settings. SparseLoCo and CrowdGPT apply feedback to multi-step endpoint pseudo-gradients.

The adjacent server defaults to `CROWDGPT_AGG_MODE = "online"`. Pools collect and cross-check contributions internally, then the server applies completed pools as they become available. Busy apply threads can coalesce ready pools. Online aggregation weights pool contributions by work and damps stale snapshots. This experiment simulates the CrowdGPT server's Nesterov coefficients and task-boundary EF rule on fixed synchronous slots. The measured deltas reflect buffer loss with constant accepted work. Pool rejection and loss of accepted training tokens are separate effects in the live system.

[Raw trajectories, reset events and discarded residual norms](pretrain12_sparse_ef.jsonl)

## Reproduction

Use the [extended FineWeb-Edu split](PRETRAIN12.md#reproduction).

```bash
python n2n_vs_relora/pretrain12_sparse_ef.py \
  --data-dir /path/to/extended-data --output-dir /path/to/results --parallel 4
```
