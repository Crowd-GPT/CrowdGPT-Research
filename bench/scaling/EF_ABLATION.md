# Can Tiny learn without gradient error feedback?

All five configurations reduced validation cross-entropy (CE) without error feedback (EF) over 192 updates. Dense NVFP4 without EF achieved 5.9843, lower than every sparse configuration even with EF. This comparison holds the token budget fixed and gives dense uploads more bandwidth.

## Validation CE

Means across seeds 0 and 1. Lower is better. Gain is final CE without EF minus final CE with EF, calculated before rounding. Both seeds favored EF at the final update in every configuration.

| Gradient upload | Sparsity | Step 12 without EF | Step 192 without EF | Step 192 with EF | Gain |
|---|---:|---:|---:|---:|---:|
| NVFP4 | 0% | 7.4142 | 5.9843 | 5.9788 | 0.0055 |
| FP8 | 50% | 7.5770 | 6.0634 | 6.0114 | 0.0520 |
| NVFP4 | 50% | 7.5778 | 6.0785 | 6.0171 | 0.0614 |
| FP8 | 75% | 7.7514 | 6.1928 | 6.0651 | 0.1277 |
| NVFP4 | 75% | 7.7508 | 6.2060 | 6.0805 | 0.1256 |

The benefit of EF grew with sparsity for both formats. The small dense NVFP4 gap warrants a longer trial. Two seeds and one epoch cannot establish equivalent convergence, especially at larger worker counts. Dense FP8 and uncompressed gradients were outside this experiment.

## Protocol

- Tiny (1.318M parameters), FineWeb-Edu, 3,072 training windows of 256 tokens, 768 held-out windows. Each seed shares initialization and data order across conditions.
- Two synchronous logical workers on one RTX 3060. Each processes eight windows per update for a global batch of 4,096 tokens and 786,432 training tokens per run.
- Muon 0.02, AdamW 0.001, gradient norm clip 1. Validation uses the decoded worker weights. All runs download dense NVFP4 weight deltas.
- Each worker ranks groups of 16 blocks by squared norm, keeping k blocks of 128 values per group before quantization. CSV k=8 and k=4 drop 50% and 75% respectively. k=0 bypasses selection. No periodic refresh.
- With EF, each worker adds its previous FP32 residual before compression and retains the difference from the decoded gradient. Without EF, the worker sends the current weighted gradient alone. The simulator still allocates residual buffers, so these runs do not measure memory savings.

## Reproduction

Run from this directory with the existing train.npy and val.npy, CUDA PyTorch 2.14.1+cu132 and torchao 0.18.0. Each command overwrites its corresponding CSV. The three files contain all 20 trajectories. Concurrent GPU use makes serial_s unsuitable for speed comparisons.

```sh
python train_scaling.py --ablate-ef
python train_scaling.py --ablate-ef --fp8
python train_scaling.py --ablate-ef --dense
```

Raw results in command order are [sparse NVFP4](ef_ablation_nvfp4.csv), [sparse FP8](ef_ablation_fp8.csv) and [dense NVFP4](ef_ablation_nvfp4_dense.csv).
