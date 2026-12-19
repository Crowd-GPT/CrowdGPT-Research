# MuLoCo with dense NVFP4 and delayed workers

The Linux CLI replays three logical workers on one CUDA GPU, starting the existing
12M decoder from random initialization. Workers train on disjoint contiguous
ranges of the pinned FineWeb-Edu stream. BF16 autocast keeps FP32 parameters,
with Muon on the hidden matrices and AdamW on embeddings and vectors. Every
task starts with fresh local optimizer state. Each worker serializes its
endpoint-minus-parent delta as dense NVFP4, without sparsity or error feedback.
The packet contains packed E2M1 values, one E4M3 scale per 16 values, an FP32
tensor scale, and the element count. The coordinator decodes accepted packets
to FP32 and runs Nesterov SGD with LR 0.5 and momentum 0.7.

## Replay

The default compute profiles are 40k, 15k, and 8k tokens/s, with uplinks of 100,
40, and 12 Mbit/s. At each two-second window boundary, an idle worker receives
two to eight whole optimizer steps. Sizing subtracts the modeled upload time
from the window and divides the remaining compute capacity into 2,048-token
steps. If a worker cannot fit the minimum, its task spans multiple windows.
Both policies replay identical assignments and arrival times. Lag is the number
of committed outer updates since the worker loaded its parent.

| Policy | Accepted lag | Weight before normalizing |
|---|---:|---|
| `fresh` | 0 | Valid tokens |
| `decay` | 0 to 2 | Valid tokens / (1 + lag) |

Both policies require at least one fresh arrival to commit an update. The
normalization uses the sum of the accepted weights. Upload counters include
rejected packets, and accepted-token counters count the actual tokens in
accepted tasks. Packets whose modeled delivery falls outside the run horizon
are pending and do not contribute to delivered tokens or bytes.

The log reports validation CE after each window, modeled time, real serial
replay time, per-worker steps and lag, accepted and rejected tokens, and
cumulative upload. A target CE is optional and reports the first qualifying
time and byte count. The replay models compute and uplink separately for each
worker. Physical network I/O, downloads, shared ingress, codec overhead in the
modeled clock, and public worker verification are outside this experiment.

## Pilot results

RTX 3060, PyTorch 2.14.1+cu132, 24 windows, pinned input digests, seeds 17 and 42.
Each policy uploaded 377.275 MB per seed. Both seeds in each policy first
reached CE ≤ 7.00 at window four, after 8 modeled seconds and 60.633 MB of
upload.

| Policy | Accepted tokens per seed | Rejected tokens per seed | Final CE, seed 17 | Final CE, seed 42 | Mean |
|---|---:|---:|---:|---:|---:|
| Fresh | 589,824 | 32,768 | 6.1544 | 6.1584 | 6.1564 |
| Decay | 622,592 | 0 | 6.1566 | 6.1588 | 6.1577 |

The additional deltas were two updates old. Decay used all delivered work and
ended 0.0013 CE higher on average. This trace showed no improvement in time or
bytes to CE 7.00. Both policies committed one update at every window boundary.

## Reproduction

Prepare the pinned `train.bin` and `val.bin` described in
[12M pretraining reproduction](PRETRAIN12.md#reproduction). Use Linux, CUDA
PyTorch with Muon, NumPy, and torchao 0.18.0. The NVFP4 codec uses TorchAO's
software quantizer and was checked on an RTX 3060.

```bash
python n2n_vs_relora/pretrain12_muloco.py \
  --data-dir /path/to/data --target-ce 7.0 > muloco-stale12.jsonl
```

The default runs 24 windows per policy and uses seeds 17 and 42. Pass
`--windows`, `--window-seconds`, `--max-lag`, or `--seeds` to change the replay.
