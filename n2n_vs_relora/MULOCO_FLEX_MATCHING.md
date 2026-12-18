# Flexible hardware matching for MuLoCo verification

**Status** — Design proposal for the Linux CLI pilot.

## Evidence

- In the 12M MuLoCo replay, dense NVFP4 used neither sparsity nor error
  feedback. Both policies reached CE 7.00 after 8 modeled seconds and 60.633 MB
  of upload per seed. Accepting two-round-old deltas with decay recovered
  32,768 tokens per seed. Mean final CE was 6.1564 for fresh-only and 6.1577
  with decay. [Slow-worker replay](MULOCO_STALE12.md#pilot-results)
- On a single RTX 3060, FP32 versus decoded BF16/NVFP4 matched replay had a
  minimum cosine of 0.99245 across first gradients and 1-, 4-, and 16-step
  deltas on 1.2M, 12M, and 50.5M models. All 36 matched comparisons passed
  0.95 and all 36 different-batch controls failed it. The corresponding
  extremes were 0.99245 and 0.72239. The 0.95 threshold has room for
  cross-device error and still needs cross-device measurements.
  [Replay tolerances](REVERIFICATION12.md#results)

## Scheduling modes

Keep the original CrowdGPT Duo as the baseline. The server pairs compatible
workers, gives each the same task, and compares their complete deltas. Its
default BF16 matchmaking uses the same backend, GPU generation and compute
capability. The strict BF16 mode also matches card class. The current
cross-generation fallback aligns training precision to FP32, while rescue
assignments preserve the settings of an already issued task.

The proposed flexible mode schedules **one producer and one independent
verifier per task**, with a worker allowed to handle several distinct tasks
over the same time window. Each pair shares an immutable parent checkpoint,
data range and order, seed, local optimizer initialization and settings,
precision profile, and number of optimizer steps. The task record pins these
fields before either worker starts.

| Example assignment | Work in the same scheduling window |
|---|---|
| H100 | Runs tasks A, B, and C, each from the checkpoint and initial optimizer state pinned for that task |
| RTX 3060 #1 | Replays all local steps of A |
| RTX 3060 #2 | Replays all local steps of B |
| RTX 3060 #3 | Replays all local steps of C |

The coordinator compares A with A, B with B, and C with C. Each accepted
pair contributes one canonical delta and its token count once. Verification
compute and transfer bytes have their own counters. A, B, and C have disjoint
token ranges and start independent optimizer trajectories. Both sides return
dense NVFP4 deltas without sparsity or error feedback.

## Choosing the fan-out

Estimate when each pair will finish using the worker's queue, checkpoint
download or cache hit, observed training throughput under the assigned
precision, encoding time, and effective upload rate. Use a conservative
initial estimate for workers with no measurements. Offer additional tasks
to a producer only while each task still has a compatible verifier and both
sides are expected to meet the deadline. Refresh the estimate as tasks
finish. If compute, VRAM, bandwidth, or verifier supply changes, let the
next window use a smaller or larger fan-out. Three RTX 3060s against one
H100 is an illustrative assignment, with capacity determined by measurements.

Start with native precision for the hardware pairings already allowed by Duo.
For the H100/RTX 3060 trial, use a shared FP32 verification profile as in the
existing cross-generation fallback, including its throughput cost when
calculating capacity. Record hardware, compute capability, precision,
optimizer and local step count on every comparison. Evaluate cross-device BF16
comparisons as a separate experiment.

## Verification and recovery

Verify the packet and pinned task identity before comparing the two decoded
deltas. Use cosine 0.95 as an initial triage threshold and record norm ratio
alongside it. A lower score holds that task for a compatible replay. When a
worker times out, reassign only its unfinished replay if the deadline and
parent age permit. Other verified tasks can proceed under the current
aggregation rules. Only verified canonical deltas are eligible for staleness
weighting, with age measured from the original parent to the commit.

A later rollback design should version weights, outer optimizer state, and
the accepted-task ledger together so recovery can restore them to the same
committed update.

## Evaluation

Compare fixed Duo and flexible scheduling with the same model, hardware,
precision profiles, codec, and total unique training-token budget. Measure
verified tokens per second, time and bytes to a common validation CE,
per-device wait time, verification overhead, rejected or expired work, and
same-task cosine and norm distributions. Include a mixed-speed run with real
uploads so modeled capacity can be checked against actual completion times.
