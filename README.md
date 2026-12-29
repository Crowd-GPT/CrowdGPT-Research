# CrowdGPT-Research

# Crowd-v1.7 benchmarks
![Image](https://raw.githubusercontent.com/Crowd-GPT/CrowdGPT-Research/refs/heads/main/images/benchv17.webp)
# Crowd-v1.6 benchmarks
![Image](https://raw.githubusercontent.com/Crowd-GPT/CrowdGPT-Research/refs/heads/main/images/benchsv16.webp)
# Crowd-v1.5 benchmarks
![Image](https://raw.githubusercontent.com/Crowd-GPT/CrowdGPT-Research/refs/heads/main/images/benchv15.webp)
# Crowd-v1 benchmarks
![Image](https://raw.githubusercontent.com/Crowd-GPT/CrowdGPT-Research/refs/heads/main/images/benchv1.png)

# Convergence research
The current 12M pretraining study asks how many communication rounds and uploaded bytes a distributed method needs to reach a shared validation loss from random initialization. Synchronous large-batch AdamW is the common baseline for independent comparisons. DiLoCo is included in the direct comparison of training methods. Worker-count comparisons use a fixed round budget and record the tokens processed.

- [Independent 12M pretraining comparisons](n2n_vs_relora/INDEPENDENT12.md)
- [Long-run 12M pretraining comparisons](n2n_vs_relora/LONG_COMPARISONS12.md)
- [Sparse error feedback under worker replacement](n2n_vs_relora/SPARSE_EF_CHURN12.md)
- [MuLoCo with dense NVFP4 and delayed workers](n2n_vs_relora/MULOCO_STALE12.md)
- [FP32, BF16 and NVFP4 replay tolerances](n2n_vs_relora/REVERIFICATION12.md)
- [Resumable transfer and Xet on zstd-compressed artifacts](n2n_vs_relora/XET_TRANSPORT12.md)
- [Flexible hardware matching for MuLoCo verification · design proposal](n2n_vs_relora/MULOCO_FLEX_MATCHING.md)
- [Earlier 12M pretraining results](n2n_vs_relora/PRETRAIN12.md)
- [3B pretraining proposal](proposal/mechuchuchu_proposal_v2.md)
- [Volunteer Broker-GPU Verification (`broker-verify-v1`) · proposal & benchmark](proposal/broker_verify_v1/README.md)
- [Checkpoint-based experiment archive](n2n_vs_relora/archive/checkpoint-based/README.md)


# Research projects for future iterations of CrowdGPT
https://huggingface.co/seneca-lm/SENECA-mini-preview

**RUST backend of CrowdGPT:** https://github.com/gbarletta/CrowdGPT

# Resources
https://github.com/drluc1/CrowdGPT-Dataset-Builder
