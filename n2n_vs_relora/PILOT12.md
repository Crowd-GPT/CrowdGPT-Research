# 12M FineWeb-Edu efficiency pilot

We compare training from scratch with identical starting weights per seed, tied token embeddings, learned positions, seven pre-LN blocks, six heads, hidden width 384, FFN width 1152, GELU and no dropout. The merged model has 11,976,960 parameters. All runs use the same 4,096-entry tokenizer, first 1,048,576 training targets and first 65,536 validation targets from the [existing split](README.md). Each stage has 64 updates of 32 sequences × 128 targets, four stages per run. Seeds 17 and 42 reverse method order within each group.

Fused AdamW uses betas (0.9, 0.95), weight decay 0.01, clipping at 1 and BF16 autocast. Peak LR is 0.001 with eight warm-up steps and cosine decay to 10%. Unless stated otherwise, schedule and optimizer reset every stage. All adapters merge and restart each stage. All vectors train except in the frozen lower blocks of top.

* full trains all weights with the common restart schedule. continuous trains all weights with one uninterrupted schedule and optimizer.
* relora uses rank 32 and unit multiplier on every matrix including both embedding tables from the first step. A starts Gaussian with variance 1/input width and B starts at zero. low_lr uses peak LR 0.0003.
* hybrid trains both embeddings densely and uses ReLoRA on block matrices. fixed also freezes A each stage, resampling it after each merge. Only B learns in each adapter.
* lokr uses a Kronecker product of a trainable 2 × 2 sign-initialized factor and a zero-initialized half-height, half-width factor for each matrix. This is one LoKr variant.
* rotate trains both embeddings and all vectors plus block matrices in pairs (0,1), (2,3), (4,5), (6,0). embed trains only embeddings and vectors. top trains embeddings, final normalization and the last two blocks.

## Measurements

Loss is final validation cross entropy in nats. PPL is exp(mean loss). Throughput divides total targets by synchronized training time over stages 2–4 across both seeds, excluding first-stage startup, evaluation and saving. Peak memory is maximum PyTorch allocated GPU memory across training stages on one RTX 4090. The implementation materializes effective matrices so adapter methods still compute dense weight gradients. Exact trainable counts and full timings are in [stages12.csv](stages12.csv).

| Method | Trainable by stage (M) | Loss 17 | Loss 42 | PPL | kTok/s | Peak MiB |
|---|---|---:|---:|---:|---:|---:|
| full | 11.977 / 11.977 / 11.977 / 11.977 | 6.3044 | 6.3222 | 551.9 | 343.1 | 677.8 |
| relora | 1.397 / 1.397 / 1.397 / 1.397 | 6.5981 | 6.6590 | 756.4 | 230.2 | 602.5 |
| hybrid | 2.859 / 2.859 / 2.859 / 2.859 | 6.2978 | 6.2686 | 535.5 | 236.9 | 612.7 |
| lokr | 3.019 / 3.019 / 3.019 / 3.019 | 6.5605 | 6.4861 | 680.8 | 263.1 | 618.5 |
| fixed | 2.343 / 2.343 / 2.343 / 2.343 | 6.2093 | 6.1939 | 493.5 | 242.3 | 607.4 |
| continuous | 11.977 / 11.977 / 11.977 / 11.977 | 6.2919 | 6.3316 | 551.0 | 357.1 | 677.8 |
| rotate | 4.604 / 4.604 / 4.604 / 4.604 | 6.3609 | 6.2706 | 553.2 | 382.7 | 545.0 |
| embed | 1.655 / 1.655 / 1.655 / 1.655 | 6.3459 | 6.4007 | 586.0 | 401.8 | 491.6 |
| top | 4.581 / 4.581 / 4.581 / 4.581 | 6.7927 | 6.7401 | 868.2 | 443.4 | 543.9 |
| low_lr | 1.397 / 1.397 / 1.397 / 1.397 | 6.8837 | 6.8700 | 969.5 | 228.8 | 602.5 |
| split | 2.343 / 2.343 / 2.343 / 2.343 | 6.2087 | 6.1941 | 493.4 | 215.9 | 510.8 |

The split implementation of fixed evaluates the base and adapter paths separately, avoiding dense block weight gradients. It achieved almost identical PPL and saved 96.6 MiB versus fixed but ran 11% slower. Small differences in PPL are consistent with BF16 operation ordering.

## Decisions

For the measured quality at fixed tokens, use fixed. It beat continuous full training in both seeds with 80.4% fewer trainable parameters, but throughput fell 32%. Dense embedding updates alone improved standard ReLoRA from 756.4 to 535.5 PPL. Freezing and refreshing A improved that to 493.5. This comparison also changes the optimizer parameter count. Lowering the standard adapter LR to 0.0003 hurt both seeds. The tested LoKr configuration did better than standard ReLoRA but trailed continuous full training.

For a speed and memory compromise, rotate used 61.6% fewer trainable parameters, 19.6% less peak memory and delivered 7.2% higher throughput than continuous. Its mean PPL was 0.4% higher and the ranking flipped across seeds. This is not evidence of equivalence. Training only the last two blocks and embeddings was fastest but hurt quality.

The run is short relative to model size. These results describe early optimization on one data prefix. No distributed communication, time to a shared target loss, long-run convergence or exhaustive hyperparameter tuning was measured. The projection and embedding choices are implementation specific.

## Reproduction

After the existing data preparation, run the following commands. Seed 17 checkpoints are saved as pilot12-METHOD.pt for pilot12.GPT.

    python pilot12.py > pilot12.jsonl
    python pilot12.py continuous rotate embed top low_lr > extra12.jsonl
    python pilot12.py split > split12.jsonl
    python summarize12.py
