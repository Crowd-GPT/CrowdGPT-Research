# Four-step DiLoCo worker scaling by inner optimizer

## Protocol

Each run starts from the same random initialization (seed 17) and uses the original pinned FineWeb-Edu training and validation binaries. The full-dense model has 11,976,960 trainable parameters. Workers are simulated sequentially on one RTX 3060 with PyTorch 2.14.1+cu132. Each worker takes the same number of local steps in a given run and processes 2,048 tokens per step. The medium-delta sweep fixes four local steps per worker and compares 1, 2, 4, 8 and 16 workers. Every run lasts 64 rounds, so doubling the number of workers doubles the training tokens at fixed local steps. Worker deltas are averaged uniformly and applied by outer Nesterov SGD (LR 0.5, momentum 0.7). Local optimizer state is initialized afresh for each worker at each round.

All optimizers use gradient norm clipping at 1.0, weight decay of 0.01 and the same round-indexed cosine LR multiplier with four warmup rounds. The sweep uses one preset peak LR per optimizer and **does no LR sweep**. The values below are experimental presets and the comparison measures these configurations at one seed.

| Inner optimizer | Peak LR | Other settings |
|---|---:|---|
| Muon | 0.02 | PyTorch Muon on hidden matrices, five Newton–Schulz steps, AdamW on embeddings and vectors at LR 0.001 |
| AdamW | 0.001 | Betas (0.9, 0.95) |
| SOAP with per-step QR | 0.001 | Both bases refreshed from step one on 384×384 blocks of each hidden matrix. AdamW on embeddings and vectors at LR 0.001 |

SOAP starts each local trajectory with identity bases. Each step updates the two gradient covariance EMAs (decay 0.95), performs one orthogonal iteration with QR on each side, and applies Adam-style moments with betas (0.9, 0.95) in that basis. The first moment is maintained in weight coordinates. The diagonal second moment follows the sorted basis indices. This run uses the blockwise variant with QR from the first update. [SOAP algorithm](https://arxiv.org/abs/2409.11321)

## Metrics

Validation CE is measured at initialization and after every round. Absolute decrease is initial CE minus final CE. Percentage decrease divides that difference by initial CE. The scaling ratio divides the absolute decrease by the one-worker decrease for the same optimizer. The reported training budget grows from 524,288 tokens at one worker to 8,388,608 tokens at 16 workers.

The nominal model FLOPs estimate is `6 × parameters × training tokens`. The optimizer matrix FLOPs estimate separately counts Muon's Newton–Schulz matrix products and SOAP's covariance, basis, projection and explicit-Q QR operations. These estimates omit elementwise optimizer arithmetic, validation, the outer optimizer and communication. The logs also record measured single-GPU training time, including local updates and aggregation.

## Results

Cells show final CE and the percentage decrease from initial CE (8.3950).

| Local steps | Inner optimizer | 1 worker | 2 workers | 4 workers | 8 workers | 16 workers |
|---:|---|---:|---:|---:|---:|---:|
| 4 | Muon | 6.1815 (26.37%) | 6.0673 (27.73%) | 5.9717 (28.87%) | 5.9137 (29.56%) | 5.8945 (29.79%) |
| 4 | SOAP with per-step QR | 6.3202 (24.72%) | 6.2605 (25.43%) | 6.2240 (25.86%) | 6.2025 (26.12%) | 6.1897 (26.27%) |
| 4 | AdamW | 6.5035 (22.53%) | 6.4355 (23.34%) | 6.4028 (23.73%) | 6.3755 (24.06%) | 6.3221 (24.69%) |

Estimated FLOPs below are in TFLOPs (10¹² operations). Each cell is ordered by 1, 2, 4, 8 and 16 workers.
The optimizer matrix column counts only leading matrix operations.

| Local steps | Model (all optimizers) | Muon matrix operations | SOAP matrix operations |
|---:|---:|---:|---:|
| 4 | 37.68 / 75.35 / 150.71 / 301.41 / 602.82 | 24.35 / 48.70 / 97.41 / 194.82 / 389.64 | 25.71 / 51.41 / 102.82 / 205.64 / 411.29 |

Muon achieved the lowest final CE at each worker count. It reached 5.9717 with four workers. Doubling to eight workers improved CE by 0.0580, and doubling again to 16 improved it by 0.0192. At 16 workers, measured serial training time was 82.2 seconds for AdamW, 173.5 seconds for Muon, and 1,001.9 seconds for SOAP.

Carry forward four-worker Muon as the main candidate and AdamW as the reference. Eight-worker Muon gives a quality-focused comparison point. SOAP finished with higher CE and took longer than Muon at every matched worker count under these presets.

[Summary CSV](pretrain12_optimizer_scaling.csv) · [Per-round logs](pretrain12_optimizer_scaling.jsonl)

## Reproduction

Prepare the original binaries with the pinned hashes in [PRETRAIN12.md](PRETRAIN12.md#reproduction).

```bash
python n2n_vs_relora/pretrain12_optimizer_scaling.py \
  --data-dir /path/to/data --output-dir /path/to/results \
  --local-steps 4 --workers 1 2 4 8 16 --optimizers muon soap_qr adamw
```

The runner writes a per-round JSONL file for each completed configuration and updates `summary.csv` after each run. Reuse the same output directory to resume an interrupted sweep with the same configuration.
