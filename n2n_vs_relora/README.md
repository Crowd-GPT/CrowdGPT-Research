# Frozen FFN growth vs repeated ReLoRA on FineWeb-Edu

See the [12M from-scratch comparison](PRETRAIN12.md) for the current study of communication rounds, validation loss and upload volume.

Run from this directory on CUDA with PyTorch, NumPy, PyArrow, tokenizers and curl.

    python prepare.py
    python experiment.py > results.jsonl
    python sweep.py > batches.jsonl

The checked-in tokenizer is the one used here. To reuse it exactly, replace the tokenizer training and save lines in prepare.py with Tokenizer.from_file('tokenizer.json') assigned to tok. The script verifies the first sample/10BT parquet shard of HuggingFaceFW/fineweb-edu by SHA-256. Rows 0–255 are validation. Rows 256–1279 fit a byte-level BPE (4,096 entries including EOS 0). Rows 256–8191 form the training pool. Packed documents end with EOS. There is no document attention mask. Training uses the same contiguous prefix in every run. Evaluation uses the first 65,536 held-out targets. The seeds change model randomness only.

## Design

A small causal GPT uses four pre-LN blocks, width 128, four heads, learned positions, context 128, tied token embeddings, GELU and no dropout. Growth changes only the FFN intermediate width (192, 1152, 2144, 3104). New input rows use normal initialization with SD 0.02 and output columns use SD 1e-6 to approximately preserve the function while allowing gradients. The old FFN runs separately until concatenation at stage end. All existing matrices including both embeddings freeze after stage one and after each subsequent expansion. All biases and normalization vectors remain trainable.

The ReLoRA variant starts at the final width with one dense warm-up stage. Each remaining stage trains fresh rank-32 factors (scale 1, zero initial output factor) on QKV, attention output and both FFN projections, plus all vectors. Embeddings freeze after warm-up. Factors merge into the base before restarting. Both methods fully reset AdamW and restart the schedule each stage.

Each stage uses 384 steps of 2,048 targets, 32-step warm-up, cosine decay to 10% of peak LR 0.001, betas (0.9, 0.95), weight decay 0.01, norm clipping at 1, BF16 autocast and FP32 evaluation. Total 3,145,728 targets per run. The comparison equalizes tokens and updates. Dense warm-up capacity, compute and trainable parameter counts differ. GPU timings cover only the synchronized training loop including optimizer steps on one RTX 4090.

## Batch measurements

At stage end before merging, compute raw trainable gradients on 128 shuffled batches of 4 sequences from a separate 65,536-token training slice. For mean squared gradient norm S and squared norm of the mean L, estimate signal (128L-S)/127 and noise 512×128×(S-L)/127. Their ratio noise/signal estimates a critical batch in tokens. A nonpositive signal gives no estimate. This is a local proxy sensitive to parameterization, correlations and optimizer preconditioning. It does not identify an optimal AdamW batch.

The separate sweep restarts the seed 17 stage-three checkpoints with seed 123 for new parameters. It uses the first 262,144 stage-four targets, fixed peak LR and schedule scaled to the step budget. Larger batches get fewer updates. There is no per-batch LR tuning.

## Local checkpoints

Seed 17 checkpoints contain merged state dictionaries. For example, load the initial trained 1M model with

    import torch
    from experiment import GPT
    model = GPT(192)
    model.load_state_dict(torch.load('grow-1.pt', map_location='cpu', weights_only=True))
    model.eval()

Use GPT(3104) for grow-4.pt and relora-4.pt. Input to forward is a packed 129-token window including the last target. Raw data, token streams and checkpoints are local and ignored by Git.

## Follow-up experiments

[Width growth and embedding LoRA](WIDTH_REPORT.md) uses the same tokenizer and data. Run in order after prepare.py.

    python width.py > width.jsonl
    python width_sweep.py > width_batches.jsonl
    python width_summary.py

The summary also writes width_params.csv. Load merged seed 17 checkpoints with width.GPT(*width.sizes[i-1]) for width-i.pt or width.GPT(*width.sizes[-1]) for embed_lora-i.pt, with i from 1 to 4. Use load_state_dict as above.

The [cold-start control](COLD_START.md) retains the original fixed-width architecture.

The [12M pilot](PILOT12.md) compares full training, adapter variants and selective block training with [per-stage counts and measurements](stages12.csv).

See the [checkpoint-based archive](archive/checkpoint-based/README.md) for experiments that start from the trained 12M models.
