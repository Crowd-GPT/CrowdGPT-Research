# Lossless codecs for NVFP4 gradient uploads

The [ZIP experiment](ZIP.md) describes the pretrained GPT-2 and K2 Horizon snapshots regenerated here. All 168 encode/decode trials passed byte equality. The benchmark uses in-memory CPU codecs. No optimizer steps, feedback residuals, weight downloads or GPU transfers enter these timings.

## Matched codec comparison

Each 4,096-token packet contributes 32 evenly spaced 64 KiB slices concatenated into one 2 MiB sample. Each codec uses exactly the same bytes once. The sampling can overweight small regions such as indices. Use this table for relative comparisons only. ZIP uses DEFLATE, 7z uses py7zr LZMA2 presets, ZPAQ uses one thread and Zstandard uses its single-threaded default. Numbers in codec names indicate levels. [All samples](codec_sample.txt) include sparse and scale-only tests.

| Model | Dense codec | Saved % | Encode ms | Decode ms | Break-even Mbps |
|---|---|---:|---:|---:|---:|
| gpt | zip1 | 19.295 | 28.59 | 6.69 | 91.75 |
| gpt | zip6 | 20.792 | 65.56 | 5.13 | 49.35 |
| gpt | zstd1 | 21.183 | 2.47 | 0.79 | 1088.94 |
| gpt | zstd3 | 21.224 | 4.29 | 0.63 | 723.93 |
| gpt | zstd9 | 21.662 | 16.47 | 0.60 | 212.92 |
| gpt | 7z1 | 21.153 | 426.81 | 26.83 | 7.82 |
| gpt | 7z6 | 23.69 | 582.34 | 22.86 | 6.57 |
| gpt | zpaq1 | 14.577 | 31.81 | 17.81 | 49.29 |
| gpt | zpaq3 | 23.244 | 417.21 | 313.90 | 5.33 |
| gpt | zpaq5 | 24.522 | 5081.81 | 4144.76 | 0.45 |
| k2 | zip1 | 16.068 | 28.54 | 6.57 | 76.77 |
| k2 | zip6 | 16.743 | 40.79 | 6.75 | 59.08 |
| k2 | zstd1 | 17.27 | 1.49 | 0.88 | 1224.84 |
| k2 | zstd3 | 17.502 | 3.59 | 0.27 | 760.51 |
| k2 | zstd9 | 17.63 | 11.24 | 0.38 | 254.42 |
| k2 | 7z1 | 17.016 | 182.20 | 16.38 | 14.38 |
| k2 | 7z6 | 18.34 | 319.23 | 15.02 | 9.21 |
| k2 | zpaq1 | 12.621 | 28.17 | 17.79 | 46.08 |
| k2 | zpaq3 | 18.246 | 409.53 | 324.58 | 4.17 |
| k2 | zpaq5 | 19.207 | 4512.03 | 4503.19 | 0.36 |

## Full packets

The [complete sweep](codec_full.txt) covers 256, 4,096 and 65,536 tokens at Zstandard levels 1 and 3. Times are medians of three runs per direction. Other CPU jobs could run concurrently. Savings in seconds equal the reduction in bytes times eight divided by the effective bits per second, less encoding and decoding. Positive numbers indicate a faster upload. Scales-only rows cover the scale stream, with dense values sent unchanged.

| 4,096-token packet | Codec | Sent MB | Saved % | Encode s | Decode s | Net s at 10 Mbps | Net s at 100 Mbps | Net s at 1 Gbps |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| gpt_4096_dense | zstd1 | 54.37 | 22.326 | 0.091313 | 0.041247 | 12.36937 | 1.11763 | -0.00754 |
| gpt_4096_dense | zstd3 | 54.51 | 22.13 | 0.169497 | 0.045115 | 12.1779 | 1.02464 | -0.09069 |
| gpt_4096_scales_only | zstd1 | 3.27 | 57.922 | 0.008798 | 0.005671 | 3.58945 | 0.34592 | 0.02157 |
| gpt_4096_scales_only | zstd3 | 3.34 | 57.064 | 0.02628 | 0.006671 | 3.51754 | 0.3221 | 0.00255 |
| gpt_4096_sparse50 | zstd1 | 28.14 | 20.712 | 0.046224 | 0.020991 | 5.81261 | 0.52077 | -0.00842 |
| gpt_4096_sparse50 | zstd3 | 28.21 | 20.503 | 0.091707 | 0.023246 | 5.70545 | 0.46709 | -0.05675 |
| k2_4096_dense | zstd1 | 495.75 | 18.266 | 0.541268 | 0.293413 | 87.79584 | 8.02837 | 0.05162 |
| k2_4096_dense | zstd3 | 495.90 | 18.241 | 1.164211 | 0.312514 | 87.03144 | 7.37409 | -0.59164 |
| k2_4096_scales_only | zstd1 | 32.81 | 51.314 | 0.055582 | 0.045466 | 27.56433 | 2.66549 | 0.17561 |
| k2_4096_scales_only | zstd3 | 33.36 | 50.504 | 0.226168 | 0.056414 | 26.94623 | 2.4403 | -0.01029 |
| k2_4096_sparse50 | zstd1 | 252.94 | 17.736 | 0.29923 | 0.154258 | 43.17495 | 3.90936 | -0.0172 |
| k2_4096_sparse50 | zstd3 | 253.01 | 17.716 | 0.636922 | 0.15803 | 42.78431 | 3.56297 | -0.35916 |

## Deployment implications

Start with Zstandard level 1 for constrained uplinks. Estimate net time saved from recent payload sizes, effective worker bandwidth and observed codec times. Bypass compression when the estimate is negative. Retest under concurrent server decode load. For a 2 Gbps server with equal shares use the lower of the client rate and 2,000 Mbps divided by the number of active uploaders. A faster uplink leaves less time for CPU work. Model convergence and real network throughput were outside this experiment.

[Reversible transforms before Zstandard](LAYOUT.md) compares sign separation, bit planes, scale differences and index packing.
