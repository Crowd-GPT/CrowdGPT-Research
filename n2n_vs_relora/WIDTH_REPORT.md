# Width growth vs ReLoRA with embedding adapters

Both methods use the [same training protocol](README.md), with 3,145,728 FineWeb-Edu targets per run, two seeds, four blocks and 16 channels per attention head. The final architecture is identical across these two arms. Both train every LayerNorm scale and offset and every projection bias. The input token table also serves as the classifier and counts once.

* **width** trains the initial model in full. Each expansion freezes every old matrix entry. Separate trainable tensors supply new columns and rows, including only new columns for the token and position tables. FFN width also grows to meet the size targets. New embedding coordinates and residual outputs start at the previous coordinate mean, with tiny random output weights for new features. LayerNorm epsilon and scales compensate for the reduced variance. New normalization coordinates initially have zero scale and offset.
* **embed_lora** starts from a random 4M model. All matrices receive rank-32 adapters from step one, including token and position tables. The effective token table is shared by lookup and output. Each stage merges updates and resets adapters and optimizer. Q, K and V have separate factors. Earlier experiments used fused QKV and 32 channels per head, so comparisons to those pilots also reflect architecture changes.

## Parameter accounting

Merged counts exclude transient factors. Trainable counts come from the optimizer parameter list before merging. The split uses matrix shapes and counts both factors of each adapter. Other matrices include attention and FFN. The two methods share token budgets but differ in trainable counts and compute.

| Method | Stage | Hidden | FFN | Merged | Trainable | Token | Position | Other matrices | LN and biases |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| width | 1 | 64 | 1,280 | 998,784 | 998,784 | 262,144 | 8,192 | 720,896 | 7,552 |
| width | 2 | 96 | 1,872 | 2,001,792 | 1,010,560 | 131,072 | 4,096 | 864,256 | 11,136 |
| width | 3 | 112 | 2,576 | 2,996,448 | 1,005,792 | 65,536 | 2,048 | 923,648 | 14,560 |
| width | 4 | 128 | 3,104 | 3,998,592 | 1,016,704 | 65,536 | 2,048 | 931,840 | 17,280 |
| embed_lora | 1 | 128 | 3,104 | 3,998,592 | 1,119,104 | 135,168 | 8,192 | 958,464 | 17,280 |
| embed_lora | 2 | 128 | 3,104 | 3,998,592 | 1,119,104 | 135,168 | 8,192 | 958,464 | 17,280 |
| embed_lora | 3 | 128 | 3,104 | 3,998,592 | 1,119,104 | 135,168 | 8,192 | 958,464 | 17,280 |
| embed_lora | 4 | 128 | 3,104 | 3,998,592 | 1,119,104 | 135,168 | 8,192 | 958,464 | 17,280 |

## Validation and gradient noise

| Method | Stage | Loss | PPL | CBS 17 | CBS 42 | Mean seconds |
|---|---:|---:|---:|---:|---:|---:|
| width | 1 | 6.42182 | 615.12 | 2458 | 1384 | 4.52 |
| width | 2 | 6.35985 | 578.16 | 3016 | 4030 | 5.38 |
| width | 3 | 6.31001 | 550.05 | 1086 | 1500 | 5.52 |
| width | 4 | 6.27156 | 529.30 | 2399 | 2589 | 5.20 |
| embed_lora | 1 | 6.43149 | 621.10 | 4100 | 3517 | 6.57 |
| embed_lora | 2 | 6.12801 | 458.52 | 4278 | 4194 | 6.61 |
| embed_lora | 3 | 5.97384 | 393.01 | 3846 | 2954 | 6.38 |
| embed_lora | 4 | 5.87157 | 354.80 | 3214 | 2698 | 6.37 |

Maximum absolute validation loss change at expansion was 0.

## Stage four sweep

| Method | Batch tokens | Loss reduction |
|---|---:|---:|
| width | 512 | 0.02188 |
| width | 2048 | 0.01006 |
| width | 8192 | 0.00409 |
| width | 16384 | 0.00301 |
| embed_lora | 512 | 0.02713 |
| embed_lora | 2048 | 0.02608 |
| embed_lora | 8192 | 0.00984 |
| embed_lora | 16384 | 0.00626 |

## Interpretation

The first-stage mean losses were close. By stage four, embedding ReLoRA reached 33.0% lower perplexity than growth. Both seeds favored ReLoRA. Growth took about 20.6 seconds of training versus 25.9 seconds for ReLoRA. The unchanged FP32 mean loss at expansion is a finite-precision observation on this validation prefix.

ReLoRA revisits old directions and can update the whole tied classifier through low-rank factors. Growth restricts classifier updates to the new columns. ReLoRA also starts wider and trains about 10–12% more parameters per stage. These differences prevent attributing the result solely to embedding adaptation.

Loss is averaged over two seeds and PPL is exp(mean loss). CBS is a gradient noise proxy in tokens. The sweep uses seed 17 and 262,144 targets per setting. ReLoRA gained nearly as much at 2,048 as at 512 tokens. Growth gained about twice as much at 512. Both gained less at 8,192 and above. This short fixed-LR comparison does not locate a precise critical batch.
