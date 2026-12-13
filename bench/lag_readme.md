# Communication and stale gradients

Run in the extracted directory using CUDA, PyTorch 2.15, torchao 0.18 and NumPy.

    python -u edu_lag.py muon adamw > lag.txt
    python -u edu_more.py > extra.txt
    python edu_budget.py lag.txt extra.txt > budget.txt

Raw columns are seed, optimizer, global sequence count, policy, number of
blocks sent per 16 (0 means dense), then worker validation cross entropy
every 24 updates through 192. The first 96 updates at B16 use the same
tokens as all 192 at B8 for each seed. Model, tokenization and optimizer
settings follow edu_wire. BF16 mixed precision with FP32 master weights.
Muon uses AdamW for tied embedding and vectors.

Three simulated workers process 4/8, 3/8 and 1/8 of each batch. For sync
all use current weights. Otherwise they read snapshots 0, 2 and 6 updates
old, clamped at initialization. Every worker receives every sequential
NVFP4 delta, including slow workers. This isolates model age without
simulating network queues, stragglers, dropped deltas or departures.
Stale data is computed and uploaded even when the server discards it.
Keep uses all gradients, discard only lag zero, cut accepts lag <= 2.
Decay multiplies by 1/(1+lag). Scalar weights are normalized by accepted
token mass. Project removes the component opposite the current gradient
when their inner product is negative. Local error feedback corrects codec
errors before server policy, without compensating discarded contributions.

Sparse uploads pad to 644 groups of 16 blocks of 128 consecutive elements.
Rank by squared norm within each group after token weighting and feedback.
Send k blocks in NVFP4 and one byte per selected index. Hold residuals in
FP32 locally. Every download is dense NVFP4 weight delta relative to the
last decoded BF16 reference. Payload assumes one FP32 scale per tensor
plus FP8 per 16 elements. MB is decimal, per worker, both directions.
Exclude initialization, headers and compute. The 10 Mbps estimate adds
20 ms per update with sequential transfers. Budget target is the first
sampled mean CE crossing, with no interpolation. NaN means unreached.

    python edu_alloc.py > alloc.txt
    python edu_budget.py lag.txt extra.txt alloc.txt > budget.txt
    python edu_plot_lag.py
    python edu_assign.py > assign.txt

The default B16 split is 8:6:2. Allocation suffixes replace it while
holding model ages fixed. The separate assign.txt is a hypothetical
barrier time model, not training time for the lag experiment. Columns
are client Mbps, policy, ms per round, seconds for 192 rounds. Rates
alternate every 12 rounds between (40,30,10) and (20,50,10) thousand
tokens/s. Adaptive uses previous measured rates without noise to minimize
the slowest completion with at least one sequence per node. Assume
dense NVFP4 each way, 2 Gbps shared server, RTT 20 ms, no overlap or
server processing costs. Do not infer loss for this changing schedule
from fixed-lag results.
