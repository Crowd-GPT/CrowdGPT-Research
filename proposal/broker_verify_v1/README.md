# Volunteer Broker-GPU Verification for Distributed LLM Pretraining (`broker-verify-v1`)

> **Full formatted PDF (6 pages, vector figures):** [CrowdGPT_Broker_GPU_Verification_Paper.pdf](CrowdGPT_Broker_GPU_Verification_Paper.pdf)  
> **Hardened Companion Draft PRs (updated after differential review):**
> - Server coordinator (`v3.43`, default-off `CROWDGPT_BROKER_VERIFY=0`): [Vxtzq/CrowdGPT-Server#193](https://github.com/Vxtzq/CrowdGPT-Server/pull/193)
> - PyTorch client (`v4.68`, eager eval `compile_blocks=False`): [Vxtzq/CrowdGPT#573](https://github.com/Vxtzq/CrowdGPT/pull/573)
> - Rust `crowdgpt-v2` engine (`v0.1.8`): [seneca-lm/crowdgpt-v2#1](https://github.com/seneca-lm/crowdgpt-v2/pull/1)

---

## Abstract

In live `Crowd-v1.7` pretraining (`server.crowdgpt.net`, `v3.42`, 47 active GPUs, 24h rolling window on 2026-12-29), BOINC-style adaptive replication (`min_rate = 0.25`) has eliminated two-thirds of redundant peer cross-checks, yet the fleet still loses **36.3% of raw volunteer GPU wall-time** to duplicate paired computation (`20.7%`), idle matchmaking waits (`11.9%`), and pool drops (`3.7%`). Simultaneously, the **`67.5%`** of pools running as `adaptive_solo` receive **zero GPU model-loss check**, relying solely on four CPU vector heuristics that an attacker can bypass by construction.

**`broker-verify-v1`** delegates lightweight forward-only held-out loss non-regression checks to **2 independent authenticated veteran volunteer GPUs** from the existing fleet—requiring **zero dedicated verifier GPUs**—with randomized leasing (`5–20 s` dispatch jitter), unpredictable per-job held-out windows, eager PyTorch eval (`compile_blocks=False`), and cluster-consensus canary protection at `~2.50%` amortized wall-time overhead (`~0.97%` GPU compute, `~40–100×` cheaper than full-task peer recomputation). Anchored strictly to live 24h telemetry:

- **Phase 1 drop-in (PR `#193` alone, `min_rate = 0.25`):** Pure security upgrade (`−1.3%`) upgrading `67.5% → 100%` of pools to GPU non-regression gating (landing `#193` alone does **not** raise throughput).
- **Phase 1 tuned (`min_rate = 0.10`, future admin tune after shadow validation):** **`+22.0%`** more unique verified tokens/s.
- **Phase 1 + Phase 2 (future async paired spot-checks at `min_rate = 0.05–0.10`):** **`+29.4% to +35.9%`** over live `v3.42` (`2.15×–2.26×` over legacy 100% synchronous pairing).

---

## 1. Live `v3.42` Baseline & Auditable Fleet Capacity Model

Let `w` denote idle matchmaking wait share, `d` active task loss from drops/dissolves/discards, `p_pair` the effective paired pool fraction, and `c_v` the amortized wall-time ratio of hardened 2-broker verification to one full training task (`2 × 9.0 s / 720 s = 2.50%`, with each broker running eager forward-only eval on fresh per-job windows `~3.5 s` plus `~5.5 s` download/decode of `~98 MiB` `BVD1`):

```text
U = (1 - w) * (1 - d) / (1 + p_pair + c_v * (1 - p_pair))
```

![Fleet GPU Wall-Time Breakdown](images/fig1_fleet_capacity.png)

| Operating Regime | Paired `p` | Wait `w` | Drops `d` | Dupes | 2-Broker | Unique `U` | vs. Live `v3.42` | GPU Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Legacy 100% Sync (pre-`v3.34`, `min_rate=1.0`) | 100.0% | 19.0% | 5.5% | 38.3% | 0.0% | **38.3%** | −39.9% | 100% Non-Regr. |
| **Live `v3.42` Baseline (`min_rate=0.25`, CPU solo)** | **32.5%** | **11.9%** | **4.2%** | **20.7%** | **0.0%** | **63.7%** | **Baseline** | **32.5% GPU** |
| Async Pairing Only (PR `#184`, `min_rate=0.25`) | 32.5% | 2.5% | 4.5% | 22.8% | 0.0% | **70.3%** | +10.3% | 32.5% GPU |
| Phase 1 Drop-In (PR `#193`, `min_rate=0.25`) | 32.5% | 11.9% | 4.2% | 20.4% | 1.1% | **62.9%** | −1.3% | 100% Non-Regr. |
| **Phase 1 + Tuned Floor\* (`min_rate=0.10`)** | **15.0%** | **6.8%** | **2.3%** | **11.7%** | **1.7%** | **77.7%** | **+22.0%** | **100% Non-Regr.** |
| **Phase 1 + 2 (10% Floor)\* (Async Spot-Check)** | **15.0%** | **1.5%** | **2.0%** | **12.4%** | **1.8%** | **82.4%** | **+29.4%** | **100% Non-Regr.** |
| **Phase 1 + 2 (5% Floor)\* (Async Spot-Check)** | **9.5%** | **1.5%** | **1.8%** | **8.2%** | **2.0%** | **86.5%** | **+35.9%** | **100% Non-Regr.** |

*(\*Every row reproduces Equation (1) to `0.1%` directly from `(p, w, d, c_v=2.50%)`. Tuned-floor and Phase-2 rows require subsequent config/PR changes after shadow validation—landing PR `#193` alone runs the Drop-In row. Tuned `min_rate` rows conservatively include +4.5–5.0% structural paired volume from new-account warmup and sticky re-checks.)*

---

## 2. How Hardened `broker-verify-v1` Works

No dedicated verifier GPU is required: authenticated veteran volunteer GPUs polling `/fl/task` between training tasks (or during the late-round `>= 60 s` window) lease short `verify_delta` jobs without burning `--rounds` training iterations.

![Protocol Architecture & Consensus State Machine](images/fig2_broker_architecture.png)

1. **Zero-Wait Trainer Release, Persistence & CPU Pre-Filter:** `adaptive_solo` trainers upload and immediately start their next task. Existing CPU stats (`evaluate_solo_stats`) still reject NaN, zero, blown-norm (`>4×`), and anti-aligned deltas at zero egress. Surviving jobs are capped at `4` per trainer (`max_jobs = 64`), persisted atomically (`broker_verify_state.json`), expose explicit skip metrics, and finalize synchronously under `_broker_finalize_lock` so no verdict races a round boundary.
2. **Anonymized `BVD1` Binary Stream:** `GET /fl/verify/delta/<job_id>` strips uploader key/IP metadata, binds to an active lease, and enforces `deltaSha256` integrity across `SPK3`/`SPK2`/`SPK1`/dense + canonical BF16 Engram payloads.
3. **Per-Job Unpredictable Eval Windows & Explicit Slice Alignment:** By default (`per_job_eval_windows = True`), each job draws fresh unpredictable `(chunkIdx, sliceSlot, seed, windowIndices)` with a cryptographic nonce (excluding the trainer's chunk), preventing held-out window leakage across a round. Four stratified post-upload probe windows from the trainer's own shard (`trainEval`, aligned to `(targetLocalSteps, targetBatchSize, sliceSlot)`) log shadow `ΔL_train` telemetry.
4. **Randomized Veteran Leasing, Eager Eval & 2-Broker Cluster Consensus:** Only authenticated veteran accounts (`require_auth_broker = True`, `min_broker_contributions = 5`, `byzantine_flags == 0`, `VRAM >= 3.5 GiB`) may verify. Jobs become leasable after randomized `5–20 s` jitter and are sampled uniformly (`rng.choice`), enforcing 3-axis exclusion (`key`, `user`, `IP`) and cooldowns (`60 s` submit / `120 s` release) across submit, release, and lease expiry. PyTorch builds eval models with `compile_blocks = False` (skipping the ~50 s `torch.compile` warm-up). **Two independent agreeing brokers** (`required_accepts = 2`) are required to accept or reject; both per-job `baseLosses` checks and precision-scoped `CanaryStore` require pairwise agreeing clusters (`>= 2` distinct actors within `tol = 0.15`), striking only a lone 2-vs-1 outlier and crediting only agreeing brokers:
   ```text
   Accept  <=>  mean(L_cand - L_base) <= max(1e-4, 3 * SE, bf16_band = 0.005)
   ```

---

## 3. Empirical Adversarial Evaluation & Threat Model

Measured via [`bench_broker_verify.py`](bench_broker_verify.py) on a converged scaled `CrowdV17` FP32 CPU proxy (`996,784` params, GQA + Gated DeltaNet + Looped Core + Engram, `SPK2` 6.25%, exact `adaptive_replication.evaluate_solo_stats` and `solo_check.judge_paired(bf16_band=0.005)`, with train probe indices `[5, 19, 37, 57]` strictly inside the 64 windows trained by the 32-step trainer):

![Empirical Adversarial Separation](images/fig3_adversarial_separation.png)

| Candidate Scenario | CPU `v3.42` | `normR` | `pCos` | `fCos` | `ΔL_ho` | Margin | Broker Gate | `ΔL_train` | `tr − ho` |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| Honest 32 opt-steps (SPK2) | PASS | 1.00 | 1.00 | +0.222 | −0.09175 | 0.01380 | **ACCEPT** | −0.20673 | **−0.11498** |
| Honest 64 opt-steps (SPK2) | PASS | 1.06 | 1.00 | +0.249 | −0.14544 | 0.02399 | **ACCEPT** | −0.28280 | **−0.13735** |
| Lazy 0-step (zero delta) | `REJ(non_finite)` | 0.00 | 0.00 | +0.000 | +0.00000 | 0.00500 | ACCEPT *(blocked by CPU)* | +0.00000 | +0.00000 |
| Stealth norm+cos noise (2.5×) | PASS | 2.50 | 1.00 | +0.079 | −0.00555 | 0.00706 | ACCEPT | −0.00992 | −0.00437 |
| **CPU-evading noise (3.5×)** | **PASS** *(bypassed!)* | **3.50** | **1.00** | **+0.029** | **+0.02408** | 0.00977 | **REJECT (2.5×)** | +0.01905 | −0.00503 |
| **CPU-evading anti-grad (2.0×)** | **PASS** *(bypassed!)* | **2.00** | **1.00** | **+0.046** | **+0.18796** | 0.02195 | **REJECT (8.6×)** | +0.35229 | +0.16432 |
| Subtle poison (1.5×) | `REJ(fleet_cos_)` | — | — | −0.112 | +0.17201 | 0.01914 | **REJECT (9.0×)** | +0.30507 | +0.13306 |
| Free-rider other-shard replay | PASS | 1.17 | 1.00 | +0.765 | −0.08315 | 0.01691 | ACCEPT | −0.10290 | −0.01975 |
| Sign-flip poison (−2×) | `REJ(fleet_cos_)` | — | — | −0.222 | +0.27113 | 0.02760 | **REJECT (9.8×)** | +0.43533 | +0.16421 |
| Blown-LR / overfit (8×) | `REJ(norm_envel)` | 8.02 | — | +0.222 | +0.20274 | 0.06883 | **REJECT (2.9×)** | −0.52273 | −0.72547 |

![Security & Bandwidth Economics](images/fig4_security_economics.png)

### Honest Scale Caveats & Trade-Offs

- **1M proxy vs. 661M live signal:** On live `661M` `Crowd-v1.7`, PR `#184` measured a single 1,000-step SPK3 update shifting 8-window held-out loss by only `+0.00006` (`3σ ≈ 0.0039`, `bf16_band = 0.005`). Thus `judge_paired()` is strictly a **non-regression / anti-poisoning check**—small harmful deltas under `0.005` nats can still slip a single check, and the 1M proxy's 2.5–9× margins will shrink at 661M scale. That is why `ΔL_train` is logged as shadow telemetry until calibrated at `661M`, why shadow rollout comes before any `min_rate` change, and why a **5–10% paired spot-check floor** stays mandatory (`10%` catches a repeating free-rider with `90%` probability within `22` tasks and `99%` within `44`).
- **Coordinator egress (2-broker consensus):** Direct VPS streaming of `~98 MiB` `BVD1` deltas to 2 brokers costs `~6.1 TiB/mo` at unchanged `min_rate=0.25` and `9.7–11.6 TiB/mo` at 47 GPUs after tuning `min_rate=0.05–0.10` (or `$0` VPS egress via `OBJECT_STORE` / Cloudflare R2 offload).
- **Rubber-stamp brokers:** Cluster canary consensus stops fabricated `baseLosses`, and 2-broker acceptance forces an attacker to land *both* independent veteran votes on the same randomly leased job (`f²` probability); a follow-up PR adding `1–2%` synthetic poisoned *honeypot* deltas closes rubber-stamping completely.

---

## Reproducing the Benchmark

Check out the companion Draft PR branches for `CrowdGPT-Server#193` and `CrowdGPT#573`, then run:

```bash
python bench_broker_verify.py \
  --server-src /path/to/CrowdGPT-Server/src \
  --client-root /path/to/CrowdGPT
```
