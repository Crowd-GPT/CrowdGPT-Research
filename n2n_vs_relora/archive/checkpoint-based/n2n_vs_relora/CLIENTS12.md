# Shared versus independent projections across 1–32 clients

## Replay verification

A verifier can reconstruct a client's update by replaying the assigned task. Independent projections require the audited client's seed. In this simulation the submitted tensor is the FP32 delta vector of all trainable parameters, including B, both embedding tables and all vectors. Each client trains 1,827,072 parameters. For each checkpoint seed we replay the second independent client on the same GPU, compare all elements exactly and repeat the comparison after adding 0.001 to every thousandth entry.

For deployment, bind each assignment to a round, unique task ID, checkpoint digest, data digest and ordering, preprocessing version, projection seed, optimizer state or reset, schedule, step count, precision and implementation. Have the coordinator choose the seed. Commit the payload before selecting an independent verifier. Check shape, dtype and finiteness, then compare the same serialized representation. For heterogeneous hardware, calibrate deviations on honest replicas and use a trusted replay to resolve disputes. A hash of the submission alone cannot establish correctness. Sampling reduces replay cost but leaves unaudited updates. A colluding verifier can lie. Replaying all assignments once roughly doubles client compute.

## Design

Each condition runs one aggregation round from each of the two [Fixed-A checkpoints](../../../LONG12.md), starting at PPL 159.52. All clients receive the same weights and disjoint contiguous data from more12.bin. Rank 8, dense embeddings and vectors, BF16 autocast, local batch 2048, fresh AdamW and peak LR 0.0002 are common. Warm-up takes one eighth of local steps followed by cosine decay. The first client always uses the same seed under both policies. Other clients either reuse it or add their client index. Each client merges its own BA before averaging models. Averaging B directly across different A would be incorrect.

The fixed-step sweep reuses client prefixes and increases total data. The fixed-token sweep partitions the same 128 batches over more clients, reducing steps per client. Both simulate clients sequentially on one GPU. No network latency, actual parallel speedup, multi-round convergence or heterogeneous replay is measured. PPL is exp(mean validation loss) on the same 65,536 targets. Loss gap is independent minus shared, so negative favors independent.

## 32 steps per client

| Clients | Local steps | Total tokens | Shared PPL | Independent PPL | Loss gap 17 | Loss gap 42 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 65,536 | 159.7377 | 159.7377 | +0.0000000 | +0.0000000 |
| 2 | 32 | 131,072 | 158.7854 | 158.7769 | -0.0001602 | +0.0000534 |
| 4 | 32 | 262,144 | 158.4493 | 158.4441 | -0.0001283 | +0.0000620 |
| 8 | 32 | 524,288 | 158.2409 | 158.2318 | -0.0001540 | +0.0000386 |
| 16 | 32 | 1,048,576 | 158.3521 | 158.3469 | -0.0000739 | +0.0000086 |
| 32 | 32 | 2,097,152 | 158.2525 | 158.2451 | -0.0000887 | -0.0000048 |

## 262,144 targets per round

| Clients | Local steps | Total tokens | Shared PPL | Independent PPL | Loss gap 17 | Loss gap 42 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 262,144 | 155.4060 | 155.4060 | +0.0000000 | +0.0000000 |
| 2 | 64 | 262,144 | 157.3108 | 157.2983 | -0.0001445 | -0.0000148 |
| 4 | 32 | 262,144 | 158.4493 | 158.4441 | -0.0001283 | +0.0000620 |
| 8 | 16 | 262,144 | 159.0653 | 159.0569 | -0.0000043 | -0.0001011 |
| 16 | 8 | 262,144 | 159.3254 | 159.3189 | +0.0000248 | -0.0001068 |
| 32 | 4 | 262,144 | 159.4129 | 159.4094 | -0.0000019 | -0.0000420 |

## Findings

Both replay checks were bitwise exact (maximum absolute error 0), and both modified submissions failed equality. This is a same-device control, not a test of independent hardware or adversarial robustness.

Independent projections changed mean PPL by less than 0.013 in every comparison. Individual seed rankings sometimes reversed. At 32 steps per client, gains flattened around eight clients despite increasing data. With fixed total targets, fewer sequential steps per client yielded less improvement. This experiment does not establish an optimal deployment size or validate a CBS increase.

## Reproduction

After preparing more12.bin and the two long-run checkpoints, run

    python clients12.py > clients12.jsonl
    python clients12.py --fixed > clients_fixed12.jsonl
    python clients_summary.py
