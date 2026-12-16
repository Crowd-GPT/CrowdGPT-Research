# Communication-Efficient Pretraining of a 3B Language Model

**Research Proposal V2 · mechuchuchu**

*Distributed pretraining from random initialization with DiLoCo, periodic LoRA merges, and shared low-rank updates for tied embeddings*

## Abstract

All workers start from the same randomly initialized causal decoder and train on disjoint token assignments from a common corpus. The coordinator uses DiLoCo to combine local updates. During each merge interval, workers train rank-8 Fixed-A adapters on attention and feed-forward projections. At the interval boundary, the coordinator folds the learned update into the backbone and starts the next interval with a fresh shared A. The embedding experiment compares a dense tied table, a frozen tied table, and a shared low-rank residual from step zero.

The primary comparison measures the cumulative worker upload required by each embedding arm to reach targets set by the dense-embedding arm on an independent calibration run. The same study measures validation loss at matched token counts, elapsed time, and total traffic in both directions. A full-parameter reference at pilot scale measures the quality cost of constraining the backbone.

## Research questions

1. Can a shared rank-64 embedding residual reach the dense-embedding arm's validation loss with at least 10× less cumulative worker upload and a matched-token loss gap of at most 0.02 nats?
2. How much does periodic adapter merging and rebasing recover relative to keeping the initial adapter basis for the entire run?
3. How does changing the DiLoCo synchronization interval from 64 to 256 local steps affect tokens to target, communication, and worker time?

## Starting evidence

The 12M FineWeb-Edu study trained from scratch for 10.49M token targets. Its Fixed-A arm used rank-32 adapters, dense embeddings, and a merge and restart at every stage. It provides a starting point for the backbone recipe. [1]

A separate 12M communication study began from trained checkpoints. DiLoCo reached a 0.08-nat loss reduction in six rounds at 64 local steps and two rounds at 256 on both tested seeds. Rank-64 SVD projection of one realized embedding delta added about 0.006 nats relative to its dense update. Those observations motivate the comparisons. The proposed runs measure whether the savings persist from initialization and across repeated merges. [2, 3]

---

## Backbone and coordinator

### Step-zero model

Create a random decoder once per seed with a pinned initialization routine, then publish its exact weights and digest. All paired arms use this same model, tokenizer, token order and held-out documents. Train on causal next-token prediction, counting valid target tokens after masking. Each logical worker receives its own training stream. Keep replicated verification work out of the training-token count and report its resource cost separately.

### DiLoCo inside a merge interval

For a projection, use **W = W₀ + BA**, with fixed shared A and trainable B initialized to zero. Train normalization parameters and the selected embedding coordinates alongside B. Workers load the exact same round parent, take their local AdamW steps, and send an endpoint-minus-parent delta in the current trainable coordinates. Use equal local steps and equal valid-token budgets in the core comparison. Combine endpoint deltas using valid-token weights. Use Nesterov outer SGD with initial candidates of outer LR 0.5 and momentum 0.7. Publish the exact accepted trainable snapshot after each round. [2, 4]

### Merge boundary

After the scheduled number of accepted tokens, apply the round's outer step and fold the resulting BA into W₀. Generate a fresh shared A from the run, layer and interval identifiers, publish its digest, and reset B to zero. The effective model immediately before and after the merge must agree within the configured numeric tolerance. Materialize the merge in FP32 before casting to the declared compute dtype. Check both effective weights and logits on a fixed fixture.

Reset the outer velocity for B when A changes. Preserve outer velocity for normalization and embedding tensors whose coordinates remain stable. In the proposed canary, local AdamW starts fresh at each new task and resumes with saved state within the same task. Apply that policy to every matched arm and test persistent local state separately if needed. Index the learning-rate schedule by accepted training tokens across rounds and merges. Within each equal-allocation task, derive the schedule position from the round parent’s token count plus the local step’s offset in global tokens.

### Comparisons that isolate the merge

Compare rotating-A merges against a persistent-A arm with the same dense embedding, token budget, rank and synchronization interval. Include a persistent-A control that resets B's outer velocity at the same token boundaries while keeping B and A, so the reset cost can be measured. A two-factor ReLoRA variant is a follow-up. It must specify aggregation over effective weight updates or explicitly test factor-space aggregation as a different rule. The mean of local BA products generally differs from the product of mean factors.

---

## Tied embeddings and communication

Use one effective embedding for input lookup and the output projection in every arm. For the residual arm, use **E = E₀ + LR**, with the common random step-zero table E₀, a shared orthonormal random right basis R, and L initialized to zero. Keep R fixed across backbone merges in the primary arm, preserving the coordinates of L and its outer velocity. The frozen control keeps E₀ fixed. The dense control trains the full tied table from the same initialization.

For token IDs, evaluate **E₀[ids] + L[ids]R**. For hidden states H, evaluate **HE₀ᵀ + (HRᵀ)Lᵀ**. Chunk the logits over tokens when needed, sum masked cross-entropy, and divide by valid targets. Verify logits and gradients against a small materialized reference.

### Follow-up basis comparison

If rank 64 misses the dense reference, test rank 128 against rank 64. A later branch can fit R from a calibration run or from a common dense-embedding warm-up. For the warm-up comparison, fork dense and low-rank arms at the same trained parent, use the same post-fork stream, and include warm-up tokens, time and traffic in every end-to-end result. Pair an SVD basis with a random basis of the same rank.

### 3B payload sizing

The illustrative decoder has 28 layers, hidden width 3,072, KV projection width 1,024, gated FFN width 8,192, and a tied 49,152-token table. The Fixed-A backbone and normalization contribute about 6.37M trainable entries. Using the earlier measured rate of 0.960 byte per trainable entry gives these decimal-MB estimates. Re-measure the rate across early, middle and late training. [3]

| Embedding arm | Trainable entries | Upload per worker per round |
| --- | ---: | ---: |
| Frozen | 6.37M | 6.12 MB |
| Rank-64 fixed right basis | 9.51M | 9.14 MB |
| Rank-128 fixed right basis | 12.66M | 12.16 MB |
| Dense tied table | 157.36M | 151.13 MB |

At equal round counts and the assumed codec rate, rank 64 uses about 16.5× less worker upload than the dense embedding arm. The 10× cumulative target therefore allows about 1.65× as many rounds at the same payload ratio. Actual time and traffic also depend on rounds to target, bootstrap, downlink snapshots, and how workers obtain the merged backbone.

---

## Experimental program

### Phase 1 · 12M from-scratch pilot

Run paired seeds 17, 42 and 73 for up to 10,485,760 valid targets per seed on the same FineWeb-Edu split. At 2,048 targets per local optimizer step per worker and two logical workers, compare 64 and 256 local steps. A round consumes 262,144 or 1,048,576 targets, respectively. Schedule backbone merges and primary reporting every 2,097,152 accepted targets in both cases. Evaluate the shared initialization and these common milestones, plus each round for diagnostic curves.

Start at 64 steps with full-parameter DiLoCo, periodic-merge Fixed-A with dense, rank-64 random or frozen embedding, and persistent-A with dense embedding. Include the matched velocity-reset control. Carry dense and rank-64 periodic-merge Fixed-A to 256 steps. Run a synchronous full-parameter reference with the same total tokens per global update as the two workers process in one local step. Use it as a quality reference and account separately for its gradient traffic. At pilot scale, repeat the dense and low-rank finalists with unquantized endpoint deltas to isolate codec effects from the parameterization.

### Phase 2 · Two-worker 3B feasibility and comparison

Validate one complete round from random initialization and one merge boundary on two physical workers. Measure peak device and host memory, initial download, snapshot reload, merge handling and valid-token throughput. Use the actual model dimensions in the run manifest. Start with a 2,048-token context and 4,096 valid targets per local optimizer step per worker if preflight supports them. Match the effective batch using accumulation when necessary.

Carry the periodic-merge dense-embedding control and the pilot's best low-rank arm to 3B at 64 and 256 steps. Add the frozen control and a full-parameter reference if feasible. With the proposed batch, select a common merge interval such as 8,388,608 accepted tokens, equivalent to 16 rounds at 64 steps or four at 256. Set the 3B total token budget and confirmation seeds before running the comparisons. Report one-round feasibility and short-budget convergence as separate deliverables.

### Optimizer and validation

Screen the periodic-merge Fixed-A arm with dense embedding for peak LR and warm-up on a calibration seed. Choose a token-indexed schedule and publish the search budget. Hold the selected schedule fixed in paired comparisons. If a method-specific LR screen is needed, give each competing arm the same tuning budget and report those results separately. Set two common CE targets from dense-only calibration, then evaluate confirmation runs with a separate held-out document split. Record the first qualifying common milestone, matched-token CE, steps, rounds, tokens and time. Report runs that exhaust the budget before reaching a target.

---

## Measurement and acceptance

**Primary outcome.** Compare cumulative application-level worker upload bytes at the first qualifying common validation milestone. Report uplink across all workers as well as per worker. Record actual traffic for failed attempts and retries, and break out accepted logical update payloads. Treat bootstrap, snapshots, merge artifacts, verification and recurring downloads as separate components of total traffic.

**Quality and cost.** Report validation CE versus tokens, upload bytes and elapsed time. Include held-out token counts, per-seed curves, current LR, clipping rate, device and host memory, encoding time, coordinator time, wait time and per-direction traffic. Show starting, middle and late-training payloads by tensor group. Report the full-parameter quality reference alongside the dense-embedding control.

**Advancement gate.** Advance a low-rank configuration on evidence that it reaches the common target at least 10× below the dense-embedding arm's cumulative upload, stays within 0.02 nats at matched-token milestones, and meets both conditions on the paired confirmation seeds. Report bytes to both targets and the spread across seeds. If a comparison falls short, report the observed trade-off and the limiting resource or quality gap. State separately whether two 3B workers completed the protocol and whether the quality gate was tested.

### Codec and network controls

Use 256-value blocks with one BF16 scale and signed Int8 values, followed by Zstd, for the primary DiLoCo wire comparison. Use the same block size, rounding and Zstd settings across arms. Record both raw body and serialized envelope sizes, and test exact packet decode against a fixture. Measure codec reconstruction error against the original endpoint delta at matched milestones.

Replay or shape 10 and 100 Mbit/s worker uplinks with 20 and 100 ms RTT, varying shared coordinator ingress independently. Keep the two-worker quality comparison on equal assignments. Add a speed-adaptive comparison only after the core experiment, counting unique valid targets and logging per-worker time, wait and accepted work.

### Interpretation

The compression rate from the earlier checkpoint-based study is a sizing input. From-scratch runs can produce different delta distributions, especially near initialization and immediately after a merge. Larger local intervals can save rounds while increasing tokens to target. Fixed-rank updates can limit the attainable CE. Report a miss against the full-parameter reference even when the low-rank embedding matches the Fixed-A dense-embedding control.

---

## CrowdGPT integration and recovery

### Artifacts and task contract

Reuse CrowdGPT task assignment, heartbeats, resumable uploads and checkpoint publication on a private two-worker coordinator, following the V1 integration appendix. [5] Pin the client and server revisions when creating the run manifest. Store the canonical step-zero model, tokenizer, shard manifests, per-interval backbone and bases, tensor layouts, exact trainable snapshots, outer state and accepted-token ledger as immutable artifacts. Pin the interval ID, round parent, artifact digests, seed, assigned shard ranges, schedule, precision and valid-token budget in each task.

An existing worker can reconstruct a new base from the canonical old base and the committed pre-merge factors if its resulting digest matches. The coordinator also publishes the canonical merged backbone for late joiners and digest mismatches. Measure both paths. At 2.97B parameters a full BF16 backbone is about 5.94 GB before compression. Record the bootstrap and merge-transfer costs alongside adapter traffic.

### Atomic publication and restart

Stage the accepted round's snapshot, optimizer velocity and ledger together. At a merge boundary, stage the merged backbone, new basis and reset state as part of the same candidate version. Verify artifacts and run the operational gate for finite values, loader compatibility and merge parity. Advance the parent pointer once with a compare-and-set. Use held-out loss for research measurements and diagnosis. Allow ordinary round-to-round fluctuations.

Resume a local task only with matching parent, interval and schedule, restoring its RNG, sampler, optimizer and completed-token state. Deduplicate upload finalization by task and payload digest. Leave the accepted parent and velocity intact if a round attempt aborts. At restart, recover the last committed version and test interruptions on both sides of the merge commit. Track assigned, processed, accepted and replicated tokens independently.

### Deliverables

Publish pinned configurations and a run manifest, initialization and merge-parity fixtures, an aggregation and codec fixture, and recovery logs across a merge boundary. Release paired loss curves, tensor-group byte counts, pilot and 3B feasibility results, and a decision on the embedding rank and synchronization interval. Document the compute budget and any unrun arms.

### References

1. CrowdGPT-Research, [12M models over 10,485,760 FineWeb-Edu targets](../n2n_vs_relora/LONG12.md).
2. CrowdGPT-Research, [Fixed-A Communication Experiments](../n2n_vs_relora/archive/checkpoint-based/crowdgpt-comm-experiments/REPORT.md).
3. CrowdGPT-Research, [Applying the Fixed-A Communication Results to a 3B Model](../n2n_vs_relora/archive/checkpoint-based/crowdgpt-comm-experiments/3B_PROJECTION.md).
4. CrowdGPT-Research, [SENECA-X Technical Report, version 3](../CrowdGPT_v1.7_v2_SENECA-X_Technical_Report_v3.pdf), Section 2.
5. mechuchuchu, [Research Proposal V1](../n2n_vs_relora/archive/checkpoint-based/mechuchuchu_proposal_v1.pdf), implementation appendix.
