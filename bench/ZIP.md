# ZIP compression of GPT-2 and K2 Horizon NVFP4 gradients

GPT-2 (124,439,808 parameters) used openai-community/gpt2 weights or a fresh initialization (seed 42). The FineWeb-Edu pilot text was decoded and retokenized with GPT-2. Each batch is a nested prefix of 256-token prediction sequences. Dropout was disabled. BF16 autocast and FP32 gradient accumulation produced one mean gradient per prefix without optimizer steps or error feedback. All parameters including tied embeddings were counted once.

torchao packed BF16 gradients into NVFP4 values, block scales and one FP32 tensor scale. Sparse packets retain eight of every sixteen 128-element blocks by squared norm and include byte indices. Each in-memory ZIP contains one DEFLATE entry. All 36 round trips passed byte equality. [Raw measurements](zip_grad.txt) include component tests for pretrained weights.

## Percentage saved relative to the corresponding packed packet

| State | Tokens | Dense L1 | Dense L6 | Sparse L1 | Sparse L6 |
|---|---:|---:|---:|---:|---:|
| Pretrained | 256 | 22.02 | 23.86 | 20.76 | 22.83 |
| Pretrained | 4,096 | 20.23 | 21.72 | 18.48 | 20.09 |
| Pretrained | 65,536 | 18.09 | 19.65 | 15.84 | 17.38 |
| Random | 256 | 20.84 | 23.67 | 22.49 | 25.47 |
| Random | 4,096 | 20.08 | 22.70 | 20.78 | 23.27 |
| Random | 65,536 | 19.56 | 22.03 | 21.03 | 23.48 |

## Pretrained 4,096-token upload

Level 1 savings in seconds equal bytes saved times eight divided by link bits/s, less encode and decode time. Negative values indicate a slowdown. The scales-only option sends the packed dense values unchanged. MB are decimal.

| Layout | Original MB | Sent MB | Codec seconds | Saved at 10 Mbps | Saved at 100 Mbps | Break-even Mbps |
|---|---:|---:|---:|---:|---:|---:|
| dense | 70.00 | 55.84 | 1.239 | 10.089 | -0.106 | 91.4 |
| sparse50 | 35.49 | 28.93 | 0.611 | 4.636 | -0.086 | 85.9 |
| scales_only | 70.00 | 65.92 | 0.079 | 3.186 | 0.248 | 413.3 |

Timing is exploratory. Three concurrent CPU jobs shared resources. Each case ran once without network overlap. GPU transfers, packet assembly, server contention and downlink are excluded. The link rates are projections. The next section extends the experiment to K2.

## K2 Horizon replication

[IFM/K2-Horizon-0.9B](https://huggingface.co/IFM/K2-Horizon-0.9B/tree/6b4f28e81b8a77c8b44465a93a452eea198d4ceb) has 1,078,285,824 measured parameters including separate input and output matrices. The same FineWeb-Edu text was retokenized with each model's tokenizer, so token budgets match but exact text boundaries differ. The K2 run used the same gradient protocol with chunked packing under one global scale per packet. All 36 K2 byte comparisons passed. [Raw K2 data](zip_k2.txt) include timings in seconds.

### Additional ZIP savings on K2 (%)

| Weights | Tokens | Dense L1 | Dense L6 | Sparse L1 | Sparse L6 |
|---|---:|---:|---:|---:|---:|
| pretrained | 256 | 17.66 | 18.34 | 17.62 | 18.34 |
| pretrained | 4096 | 16.89 | 17.65 | 16.52 | 17.29 |
| pretrained | 65536 | 15.84 | 16.68 | 14.63 | 15.44 |
| random | 256 | 17.42 | 18.24 | 18.55 | 19.48 |
| random | 4096 | 13.81 | 14.11 | 14.25 | 14.58 |
| random | 65536 | 13.21 | 13.53 | 13.19 | 13.53 |

### Pretrained models at level 6

| Model | Tokens | Values saved | Scales saved | Dense saved | Sparse saved | Dense ZIP MB | Sparse ZIP MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-2 | 256 | 19.91% | 55.47% | 23.86% | 22.83% | 53.3 | 27.38 |
| GPT-2 | 4096 | 17.50% | 55.53% | 21.72% | 20.09% | 54.79 | 28.36 |
| GPT-2 | 65536 | 14.76% | 58.81% | 19.65% | 17.38% | 56.24 | 29.32 |
| K2 | 256 | 14.76% | 46.94% | 18.34% | 18.34% | 495.32 | 251.07 |
| K2 | 4096 | 13.87% | 47.88% | 17.65% | 17.29% | 499.49 | 254.31 |
| K2 | 65536 | 12.41% | 50.86% | 16.68% | 15.44% | 505.34 | 260.0 |

### K2 upload time at 4,096 tokens with pretrained weights

Positive savings mean faster transfers. Scales-only compression leaves the dense FP4 values unchanged. The K2 CPU pool allowed eight concurrent jobs, versus three for GPT-2. Treat codec times as single-run observations under contention. Each projection adds encoding and decoding to serialized transfer time.

| Layout | Level | Raw MB | Sent MB | Encode s | Decode s | Saved s at 10 Mbps | Saved s at 100 Mbps | Break-even Mbps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 1 | 606.536 | 504.089 | 9.881 | 2.536 | 69.540 | -4.221 | 66.004 |
| dense | 6 | 606.536 | 499.492 | 12.811 | 3.061 | 69.763 | -7.308 | 53.954 |
| sparse50 | 1 | 307.480 | 256.681 | 4.625 | 2.274 | 33.740 | -2.835 | 58.906 |
| sparse50 | 6 | 307.480 | 254.306 | 6.858 | 1.084 | 34.597 | -3.688 | 53.563 |
| scales_only | 1 | 606.536 | 575.355 | 0.617 | 0.225 | 24.102 | 1.652 | 296.253 |
| scales_only | 6 | 606.536 | 574.271 | 1.762 | 0.261 | 23.789 | 0.558 | 127.592 |

Use measured effective upload bandwidth and local codec timings to choose a mode. Compare the saved transfer time against both CPU costs. Check server decode capacity under simultaneous uploads before deployment. These tests cover individual gradient snapshots. Multi-step residuals and weight deltas remain untested.

[Lossless codec comparison](CODECS.md) covers ZIP, Zstandard, 7z and ZPAQ.
