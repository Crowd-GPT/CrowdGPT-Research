# Resumable transfer and Xet on compressed MuLoCo artifacts

For successive artifacts, zstd alone and zstd plus Xet sent almost the same
payload. The two seeds produced zero reused Xet chunks between different
rounds. With 1 MiB zstd frames as input, Xet added **0.15%** to checkpoint
payloads and **0.16%** to packed delta payloads. An exact repeat reused all
data chunks and wrote a 336-byte shard per object.

## zstd alone versus zstd plus Xet

The table sums new artifacts across seeds 17 and 42. It excludes exact-repeat
controls. “zstd only” counts the exact bytes in the compressed artifact.
“zstd + Xet” counts the local CAS client's reported xorb and shard bytes.
The figures exclude HTTP and TLS framing.

| Artifact | New objects | zstd only, total bytes | zstd + Xet, total bytes | Difference | zstd only at 20 Mbit/s per object | zstd + Xet at 20 Mbit/s per object |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 checkpoint | 14 | 620,304,848 | 621,237,158 | +0.150% | 17.723 s | 17.750 s |
| Mixed NVFP4/BF16 delta | 12 | 70,761,526 | 70,877,064 | +0.163% | 2.359 s | 2.363 s |

The 20 Mbit/s columns divide payload bytes by link rate. A real deployment
would add connection and storage latency. Encoding independent zstd frames
took a mean of **212 ms/checkpoint** and **32 ms/delta**, including local I/O
and launching zstd for each frame. Both routes pay that cost. For the
compressed inputs, Xet's additional local CAS upload stage averaged
**141 ms/checkpoint** and **16 ms/delta**. These stage timings include local
storage work and do not measure WAN throughput.

For comparison, Xet without the outer zstd layer wrote **635,099,260 bytes**
from **670,813,808 raw checkpoint bytes** (5.32% smaller) and **75,380,835 bytes**
from **81,414,240 packed delta bytes** (7.41% smaller). Xet reported zero
deduplicated bytes for these new objects as well. The smaller xorb payloads
come from Xet's internal compression. [Xet xorb format](https://huggingface.co/docs/xet/en/xorb)

The exact repeat control was a separate Xet commit using the same serialized
bytes in the same CAS. It included no new xorb data and wrote 336 bytes of
shard metadata for every series and seed. Local CAS downloads reconstructed
those bytes with matching SHA-256. The CrowdGPT retry path can also avoid
retransmission for an admitted result by obtaining the stored receipt for
the same attempt and packet digest.

The client pilot design selects zstd plus Xet as an optional artifact
backend. Compare it with zstd over the resumable HTTP path on the same link.
Measure new and repeated artifacts separately, including encode and decode
time, retransmitted bytes, and time until the coordinator accepts the result.

## ByteGrouping4LZ4

We reran the same two seeds, with separate clean local CAS instances for
Xet's default `auto`, forced `lz4`, and forced `bg4-lz4`. The last policy
groups bytes by their position modulo four before LZ4 compression. Each row
uses the same input artifacts across policies. The reported object sizes
include both xorbs and shards. [Xet xorb compression](https://huggingface.co/docs/xet/xorb)

| Artifact | Xet auto, MB/object | LZ4, MB/object | ByteGrouping4LZ4, MB/object | ByteGrouping4LZ4 vs auto |
| --- | ---: | ---: | ---: | ---: |
| FP32 checkpoint | 45.36423 | 47.96496 | 45.36423 | identical |
| Packed NVFP4/BF16 delta | 6.28174 | 6.28162 | 6.28322 | +0.0237% |
| zstd checkpoint chunks | 44.37408 | 44.37408 | 44.37408 | −82 bytes total |
| zstd packed delta chunks | 5.90642 | 5.90642 | 5.90636 | −780 bytes total |

The checkpoint savings over plain LZ4 were 5.42%. Reading the xorb headers
confirmed that auto already chose ByteGrouping4LZ4 for 10,309 of 10,496
checkpoint chunks (98.2%). Those xorb counts and bytes matched the forced
policy exactly. Auto used ByteGrouping4LZ4 on just 18 of 1,333 packed delta
chunks. Forced grouping made the mean packed delta 1,488 bytes larger than
auto. After zstd, each policy stored over 99.9% of chunks without a second
compression layer.

In this local CAS run the median times for auto versus forced grouping were
203 versus 215 ms for checkpoints and 23 versus 40 ms for packed deltas.
These include local storage and Xet processing. At 20 Mbit/s the two packed
delta sizes both give a modeled transfer of 2.51 s. The measured local CAS
timings do not estimate WAN overhead. All 24 exact-repeat controls restored
the source bytes by SHA-256 and uploaded no new xorbs.

## Interruption test

The Linux worker's HTTP adapter was tested against a loopback server with
a **4,195,608-byte** payload made of four independently compressed blocks.
The test used three different failure conditions:

- The initial download closed after 2,097,152 bytes. The next request asked for
  the remaining 2,098,456 bytes with Range. The final SHA-256 matched.
  A separate case covered a server that ignores Range and returns HTTP 200.
- The multipart destination stored parts 1 and 2 but closed the connection
  before acknowledging part 2. The next client requested the saved part list
  and sent parts 3 through 5. Across both requests, the destination received
  exactly 4,195,608 payload bytes.
- The coordinator stored the final receipt and closed the connection before
  returning it. The next client recovered the stored receipt without sending
  another part.

The loopback test exercises the worker's wire behavior. A deployed
coordinator still needs to implement upload sessions, part URL issuance,
and receipt persistence. The Xet benchmark uses a filesystem-backed CAS
and does not access a Hugging Face bucket.

## Reproduction

Each seed trains six four-step Muon + AdamW trajectories from successive
checkpoints on an RTX 3060. Each trajectory consumes 4,096 valid FineWeb-Edu
tokens and the coordinator simulator applies that trajectory's decoded
delta with an outer SGD Nesterov update. Each round uses a different token
range from the same dataset. The checkpoints contain 11,976,960 parameters and are stored as FP32
safetensors. The worker codec stores 2D updates in NVFP4 and 1D updates in
BF16, for 6,784,520 bytes per update before zstd. For the extra compression
arm, zstd 1.5.7 at level 1 encodes each 1 MiB slice as a separate frame.
Each series uses an empty local CAS and one upload commit per sample.

The run used PyTorch 2.14.1+cu132, TorchAO 0.18.0, and hf-xet 1.8.0. The
FineWeb-Edu token file and preparation are documented in [MULOCO_STALE12.md](MULOCO_STALE12.md).
The input SHA-256 was `833ce3a8c63f73f4d6477a8e672068491b3cba9cec7ab3bad8393f6fa7c4e9b6`.
From the Research checkout with the v1p7 client available as a sibling and
`train.bin` prepared, run:

```sh
for seed in 17 42; do
  HF_XET_TELEMETRY_ENABLED=0 PYTHONPATH=../CrowdGPT \
    python n2n_vs_relora/xet_transport12.py --tokens /path/to/train.bin --seed "$seed"
done
```

The per-object counters and timings are in [xet_transport12.jsonl](xet_transport12.jsonl).
Add `--xet-policies auto lz4 bg4-lz4` to each invocation to reproduce
the [ByteGrouping4LZ4 counters](xet_transport12_bg4.jsonl), including chunk
headers counted by compression scheme.
