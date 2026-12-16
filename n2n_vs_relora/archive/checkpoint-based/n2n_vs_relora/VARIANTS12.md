# Fixed-A variants at a shared 12M checkpoint

Each seed starts from its own [10.49M-target Fixed-A checkpoint](../../../LONG12.md). All alternatives use that same starting point within a seed, including the dense control. Starting PPL is 159.52. Training continues on 1,048,576 new targets from FineWeb-Edu shard rows 8192–10239 using the existing tokenizer. Validation uses the same 65,536 held-out targets. The pilot compares continuation recipes, not training from scratch.

## Update rules

* r8 through r256 use Gaussian fixed A with entry variance 1/input width and zero B at each restart. No rank-specific LR or scaling adjustment was made.
* orth32 uses QR to orthonormalize the rows of the rank-32 Gaussian matrix.
* mixed uses dense weights in two rotating blocks (3 and 4 first, advancing two modulo seven), with rank 32 elsewhere.
* shared and independent simulate two local clients on a single GPU. Clients use the same initial global weights and disjoint data. Only their projection seed policy differs. After 32 local steps, each merges its adapter. The server averages the two dense models with equal weights. Raw B factors from different bases must not be averaged directly.
* full updates every parameter. All methods train embeddings, LayerNorm and biases densely.

Four rounds use 262,144 targets each, 4096 per local step. Single-client runs take 64 steps per round. Each round restarts AdamW and the cosine schedule at peak LR 0.001 with warm-up over the first eighth. Throughput measures serial training and merging over rounds 2–4 excluding projection setup, evaluation and communication. PPL is exp(mean final validation loss).

## CBS probe

Before continuation, use 64 shuffled batches of 2048 targets from the first 131,072 targets of the [previous probe](CBS12.md). For frozen A, map each raw B gradient back to its dense update direction via grad(B) × A. Dense gradients enter unchanged. For two clients, split each batch equally and average these mapped gradients before measuring noise. This is a one-step gradient proxy with fixed projections. It does not capture local AdamW drift or establish a maximum client count. The previous report used raw parameter coordinates and a larger sample, so compare within this table. Pooled CBS divides summed noise by summed signal across seeds.

| Method | Trainable per client | CBS 17 | CBS 42 | Pooled | Final PPL | kTok/s |
|---|---:|---:|---:|---:|---:|---:|
| r32 | 2,343,168 | 46,218 | 48,695 | 47,425 | 160.40 | 242.7 |
| r64 | 3,031,296 | 44,463 | 47,267 | 45,825 | 163.14 | 245.4 |
| r128 | 4,407,552 | 41,362 | 45,684 | 43,417 | 167.22 | 246.1 |
| r256 | 7,160,064 | 38,874 | 43,275 | 40,970 | 174.74 | 255.2 |
| orth32 | 2,343,168 | 46,208 | 48,891 | 47,510 | 160.32 | 246.0 |
| mixed | 5,095,680 | 42,230 | 45,175 | 43,647 | 171.81 | 267.2 |
| shared | 2,343,168 | 46,218 | 48,695 | 47,425 | 162.16 | 241.3 |
| independent | 2,343,168 | 51,032 | 53,708 | 52,333 | 162.15 | 248.5 |
| full | 11,976,960 | 36,520 | 40,824 | 38,541 | 183.75 | 353.6 |
| r8 | 1,827,072 | 47,923 | 50,163 | 49,018 | 158.79 | 202.9 |
| r16 | 1,999,104 | 47,148 | 49,287 | 48,196 | 159.12 | 231.0 |
| shared_lr2 | 2,343,168 | 46,218 | 48,695 | 47,425 | 154.83 | 195.2 |
| independent_lr2 | 2,343,168 | 51,032 | 53,708 | 52,333 | 154.82 | 202.4 |

## Findings

Independent rank-32 projections increased the pooled proxy by 10.3% relative to shared projections in this two-client setup. Projection differences can reduce the mean gradient signal and inflate the ratio without improving learning. Final PPL differed by only 0.01 at either LR. The exploratory lr2 runs reduced peak LR to 0.0002 after observing deterioration at 0.001. Their pre-update probes are duplicates. The lower LR improved both policies to about 154.8. No large-batch speedup was demonstrated.

The single-client rank sweep favored rank 8 at the common LR for both CBS and PPL. Orthogonalization changed little. Mixed dense blocks and higher ranks did not help under these settings. The dense control starts from Fixed-A with a fresh optimizer, so it cannot replace an independently trained Full baseline. Timing across separate launches is noisy.

## Reproduction

    python more12.py
    python variants12.py > variants12.jsonl
    python variants12.py r8 r16 >> variants12.jsonl
    python variants12.py shared_lr2 independent_lr2 >> variants12.jsonl
    python variants_summary.py

[Per-round measurements](variants12.csv) include the starting gradient statistics on the first row of each run.
