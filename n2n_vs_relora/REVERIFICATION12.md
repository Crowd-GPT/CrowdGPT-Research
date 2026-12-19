# FP32, BF16 and NVFP4 replay tolerances

The CUDA benchmark uses three widths of the same causal decoder, including the
12M pilot. Each trial starts from identical FP32 master parameters. The
reference computes forward and backward in FP32 with TF32 disabled. The other
trajectory uses BF16 autocast. Both use the same sequence batches, and their
local Muon and AdamW optimizers start with empty state and the same learning
rates. The benchmark measures the first gradient before clipping and each
endpoint-minus-parent delta after 1, 4, and 16 optimizer steps. A separate BF16
trajectory starts from the same weights and reads disjoint batches as a
negative control.

Each vector gets four comparisons: raw FP32 against raw BF16, raw FP32 against
an NVFP4-packed BF16 result, NVFP4-packed FP32 against NVFP4-packed BF16, and
raw BF16 against NVFP4-packed BF16 to isolate codec error. Packed vectors are
serialized and reconstructed from packet bytes. The benchmark uses the
[MuLoCo pilot codec](MULOCO_STALE12.md), with dense NVFP4 and no error feedback.
It reports cosine distance (`1 − cosine`) and relative L2 error
(`||candidate − reference|| / ||reference||`).

For each vector type and comparison, the candidate tolerance is twice the
largest matched error on calibration seeds 17 and 42 across all three model
sizes. A replay passes if both errors stay inside their limits. Seed 73 is
held out from calibration. A different batch is one negative control for
these measurements. Hardware variation, optimizer/backend differences,
faulty or adversarial submissions, and similarly distributed alternative work
need their own evaluation before using these tolerances for public nodes.

## Results

RTX 3060, PyTorch 2.14.1+cu132, torchao 0.18.0, and 2,048 next-token targets per
local step. Each cell shows the lowest matched cosine across seeds 17, 42, and
73. The two numbers are for raw FP32 versus raw BF16, then raw FP32 versus the
decoded BF16 worker packet.

| Parameters | First gradient | 1-step delta | 4-step delta | 16-step delta |
|---|---|---|---|---|
| 1,202,432 | 0.999980 / 0.995264 | 0.996655 / 0.993451 | 0.998134 / 0.993769 | 0.998940 / 0.994487 |
| 11,976,960 | 0.999973 / 0.995512 | 0.995821 / 0.992449 | 0.997973 / 0.993552 | 0.998697 / 0.994126 |
| 50,505,216 | 0.999980 / 0.995486 | 0.996398 / 0.993263 | 0.998357 / 0.993994 | 0.998985 / 0.994418 |

The table below gives the calibrated limits as **minimum cosine / maximum
relative L2** (rounded for display). The CLI prints the full precision values.

| Vector | Raw FP32 vs raw BF16 | Raw FP32 vs packed BF16 | Packed FP32 vs packed BF16 |
|---|---|---|---|
| First gradient | 0.999951 / 1.40% | 0.990527 / 19.47% | 0.997028 / 10.90% |
| 1-step delta | 0.991687 / 18.25% | 0.985114 / 24.46% | 0.982414 / 26.61% |
| 4-step delta | 0.996004 / 12.65% | 0.987174 / 22.77% | 0.986912 / 22.90% |
| 16-step delta | 0.997511 / 9.98% | 0.988252 / 21.71% | 0.987675 / 22.21% |

All 48 held-out matched comparisons passed both limits and all 48 held-out
different-batch comparisons failed at least one limit. The 1-step delta needed
the widest tolerance in the direct raw-to-packed check. Use the limits for the
actual comparison and local step count when interpreting these replay results.

## Reproduction

Use the same pinned `train.bin` and CUDA dependencies as the
[MuLoCo pilot](MULOCO_STALE12.md#reproduction). The command emits per-trial JSONL
comparisons followed by calibration and holdout summaries.

```bash
python n2n_vs_relora/pretrain12_reverification.py \
  --data-dir /path/to/data > reverification12.jsonl
```

The final seed supplied to `--seeds` is the holdout. `--steps` selects local
optimizer step counts and `--margin` changes the calibration multiplier.
