# Reversible transforms before Zstandard level 1

Full 4,096-token pretrained packets from the [codec sweep](CODECS.md) were reused. The reference is ordinary Zstandard level 1 on packed NVFP4, including scales and sparse indices. Each run checks the decoded packet byte for byte. All 90 round trips passed.

* Sign separation packs the two sign bits per byte separately from the six magnitude bits.
* Plane separation groups the four bit positions of each FP4 code into four streams. Both transforms operate on 64 KiB tiles using x86 BMI2.
* Delta replaces each FP8 scale byte after the first with its difference from the preceding byte modulo 256. The global scale is unchanged.
* Index packing combines two block indices in one byte because each group has 16 blocks. Index tests have a separately timed reference.

Times are medians of three trials. The total includes transformation, compression, decompression and reversal, including the writable copy for reversal. Input staging, validation, GPU transfers and network contention are excluded. Positive gains mean a shorter projected upload relative to the reference in the same run. The formula adds CPU time to transmitted bits divided by effective bandwidth. Small differences may reflect timing noise. Data sizes are decimal MB.

## [layout.txt](./layout.txt)

| Packet | Mode | MB | CPU s | Gain at 10 Mbps (s) | Gain at 100 Mbps (s) | Gain at 1 Gbps (s) |
|---|---|---:|---:|---:|---:|---:|
| gpt_4096_dense | plain | 54.370 | 0.1315 | 0.0000 | 0.0000 | 0.0000 |
| gpt_4096_dense | delta | 54.534 | 0.1657 | -0.1653 | -0.0473 | -0.0355 |
| gpt_4096_dense | sign | 54.181 | 0.1747 | 0.1083 | -0.0281 | -0.0418 |
| gpt_4096_dense | plane | 53.930 | 0.1456 | 0.3381 | 0.0211 | -0.0106 |
| gpt_4096_dense | sign_delta | 54.344 | 0.1790 | -0.0270 | -0.0455 | -0.0473 |
| gpt_4096_dense | plane_delta | 54.096 | 0.1503 | 0.2006 | 0.0031 | -0.0167 |
| gpt_4096_sparse50 | plain | 28.135 | 0.0670 | 0.0000 | 0.0000 | 0.0000 |
| gpt_4096_sparse50 | delta | 28.219 | 0.0848 | -0.0845 | -0.0245 | -0.0185 |
| gpt_4096_sparse50 | sign | 28.235 | 0.0961 | -0.1091 | -0.0371 | -0.0299 |
| gpt_4096_sparse50 | plane | 28.208 | 0.0813 | -0.0726 | -0.0201 | -0.0149 |
| gpt_4096_sparse50 | sign_delta | 28.318 | 0.0984 | -0.1774 | -0.0460 | -0.0328 |
| gpt_4096_sparse50 | plane_delta | 28.291 | 0.0833 | -0.1412 | -0.0288 | -0.0176 |
| k2_4096_dense | plain | 495.748 | 0.8291 | 0.0000 | 0.0000 | 0.0000 |
| k2_4096_dense | delta | 497.288 | 1.1284 | -1.5317 | -0.4225 | -0.3116 |
| k2_4096_dense | sign | 495.612 | 1.3659 | -0.4282 | -0.5259 | -0.5357 |
| k2_4096_dense | plane | 494.388 | 1.0707 | 0.8460 | -0.1328 | -0.2307 |
| k2_4096_dense | sign_delta | 497.152 | 1.3817 | -1.6764 | -0.6650 | -0.5639 |
| k2_4096_dense | plane_delta | 495.928 | 1.1010 | -0.4165 | -0.2863 | -0.2733 |
| k2_4096_sparse50 | plain | 252.945 | 0.4482 | 0.0000 | 0.0000 | 0.0000 |
| k2_4096_sparse50 | delta | 254.090 | 0.5972 | -1.0654 | -0.2406 | -0.1581 |
| k2_4096_sparse50 | sign | 253.240 | 0.7445 | -0.5325 | -0.3199 | -0.2986 |
| k2_4096_sparse50 | plane | 252.523 | 0.5852 | 0.2002 | -0.1032 | -0.1336 |
| k2_4096_sparse50 | sign_delta | 254.385 | 0.7493 | -1.4539 | -0.4164 | -0.3127 |
| k2_4096_sparse50 | plane_delta | 253.669 | 0.5847 | -0.7161 | -0.1944 | -0.1422 |

## [layout_index.txt](./layout_index.txt)

| Packet | Mode | MB | CPU s | Gain at 10 Mbps (s) | Gain at 100 Mbps (s) | Gain at 1 Gbps (s) |
|---|---|---:|---:|---:|---:|---:|
| gpt_4096_sparse50 | plain | 28.135 | 0.0667 | 0.0000 | 0.0000 | 0.0000 |
| gpt_4096_sparse50 | index | 28.142 | 0.0823 | -0.0207 | -0.0161 | -0.0157 |
| gpt_4096_sparse50 | plane_index | 28.214 | 0.0808 | -0.0775 | -0.0205 | -0.0148 |
| k2_4096_sparse50 | plain | 252.945 | 0.4395 | 0.0000 | 0.0000 | 0.0000 |
| k2_4096_sparse50 | index | 252.923 | 0.5792 | -0.1224 | -0.1379 | -0.1395 |
| k2_4096_sparse50 | plane_index | 252.501 | 0.5664 | 0.2275 | -0.0915 | -0.1234 |

## Interpretation
 
Index packing alone changed K2 sparse size by only 21,589 bytes saved and increased GPT-2 by 6,279 bytes. For K2 sparse, combining planes with index packing saved 0.23 s at 10 Mbps but cost 0.09 s at 100 Mbps. GPT-2 sparse gained no time from any transform at the tested rates.

Plain Zstandard level 1 remains the default. At 10 Mbps, separating planes on dense packets saved about 0.34 seconds for GPT-2 and 0.85 seconds for K2. At 100 Mbps the K2 gain reversed. Byte differences increased the compressed scale cost in both dense cases. Check each layout independently before enabling it for sparse traffic. The study covers one snapshot per model and excludes weight updates and error feedback.

To reproduce, compile nv_layout.c with gcc -O3 -march=native -shared -fPIC nv_layout.c -o /tmp/layout.so on a BMI2 CPU. Run python edu_layout.py /tmp/pkts /tmp/layout.so against packets from edu_packets.py. The optional extra argument selects the separate sparse index comparison.
