# Volunteer Broker-GPU Verification for Distributed LLM Pretraining (`broker-verify-v1`)

> **Full formatted PDF (6 pages, vector figures):** [CrowdGPT_Broker_GPU_Verification_Paper.pdf](CrowdGPT_Broker_GPU_Verification_Paper.pdf)  
> **Companion Draft PRs (20/20 CI green):**
> - Server coordinator (`v3.43`, default-off `CROWDGPT_BROKER_VERIFY=0`): [Vxtzq/CrowdGPT-Server#193](https://github.com/Vxtzq/CrowdGPT-Server/pull/193)
> - PyTorch client (`v4.67`): [Vxtzq/CrowdGPT#573](https://github.com/Vxtzq/CrowdGPT/pull/573)
> - Rust `crowdgpt-v2` engine (`v0.1.7`): [seneca-lm/crowdgpt-v2#1](https://github.com/seneca-lm/crowdgpt-v2/pull/1)

---

## Abstract

In live `Crowd-v1.7` pretraining (`server.crowdgpt.net`, `v3.42`, 47 active GPUs, 24h rolling window on 2026-12-29), BOINC-style adaptive replication (`min_rate = 0.25`) has eliminated two-thirds of redundant peer cross-checks, yet the fleet still loses **36.3% of raw volunteer GPU wall-time** to duplicate paired computation (`20.7%`), idle matchmaking waits (`11.9%`), and pool drops (`3.7%`). Simultaneously, the **`67.5%`** of pools running as `adaptive_solo` receive **zero objective model-loss evaluation**, relying solely on four CPU vector heuristics that an attacker can bypass by construction.

**`broker-verify-v1`** delegates lightweight forward-only held-out loss verification to independent online volunteer GPUs from the existing fleet—requiring **zero dedicated verifier GPUs**—at `~1.1%` wall-time overhead (`~0.35%` GPU compute, `~100–290×` cheaper than full-task peer recomputation). Anchored strictly to live 24h telemetry:

- **Phase 1 drop-in (`min_rate = 0.25`):** Throughput-neutral (`−0.6%`) while upgrading `67.5% → 100%` of pools to GPU objective loss gating.
- **Phase 1 tuned (`min_rate = 0.10`, unlocked safely by Broker-GPU):** **`+23.3%`** (`+20% to +27%`) more unique verified tokens/s.
- **Phase 1 + Phase 2 (`Broker-GPU` + async paired spot-checks at `min_rate = 0.05–0.10`):** **`+30.7% to +37.4%`** over live `v3.42` (`2.17×–2.29×` over legacy 100% synchronous pairing).

---

## 1. Live `v3.42` Baseline & Expected Fleet Gains

Let `w` denote idle matchmaking wait share, `d` active task loss from drops/dissolves/discards, `p_pair` the effective paired pool fraction, and `c_v` the wall-time ratio of one broker verification to one full training task (`~8.0 s / 720 s = 1.11%` warm-cache, including `~2.5 s` forward-only GPU compute for `65,536` tokens plus `~5.5 s` download/decode of `~98 MiB` `BVD1`):

```text
U = (1 - w) * (1 - d) / (1 + p_pair + c_v * (1 - p_pair))
```

![Fleet GPU Wall-Time Breakdown](images/fig1_fleet_capacity.png)

| Operating Regime | Paired `p` | Idle Wait | Dupes | Broker | Unique `U` | vs. Live `v3.42` | Obj. Coverage |
|---|---:|---:|---:|---:|---:|---:|---|
| Legacy 100% Sync (pre-`v3.34`, `min_rate=1.0`) | 100.0% | 19.0% | 38.3% | 0.0% | **38.3%** | −39.9% | 100% GPU |
| **Live `v3.42` Baseline (`min_rate=0.25`, CPU solo)** | **32.5%** | **11.9%** | **20.7%** | **0.0%** | **63.7%** | **Baseline** | **32.5% GPU** |
| Async Pairing Only (PR `#184`, `min_rate=0.25`) | 32.5% | 2.5% | 22.8% | 0.0% | **70.3%** | +10.3% | 32.5% GPU |
| Phase 1 Drop-In (Broker-GPU, `min_rate=0.25`) | 32.5% | 11.9% | 20.6% | 0.5% | **63.3%** | −0.6% | 100% GPU |
| **Phase 1 + Tuned Floor (Broker-GPU, `min_rate=0.10`)** | **15.0%** | **6.8%** | **11.8%** | **0.7%** | **78.5%** | **+23.3%** | **100% GPU** |
| **Phase 1 + 2 (10% Floor, Broker + Async Spot-Check)** | **15.0%** | **1.5%** | **12.5%** | **0.8%** | **83.3%** | **+30.7%** | **100% GPU** |
| **Phase 1 + 2 (5% Floor, Broker + Async Spot-Check)** | **9.5%** | **1.5%** | **8.3%** | **0.9%** | **87.5%** | **+37.4%** | **100% GPU** |

*(Tuned `min_rate` rows conservatively include +4.5–5.0% structural paired volume from new-account warmup and sticky re-checks. An uncounted secondary gain is reduced update staleness as slow-partner merge barriers drop from `poolLag` p90 = `91/128`.)*

---

## 2. How `broker-verify-v1` Works

No dedicated verifier GPU is required: existing volunteer GPUs polling `/fl/task` between training tasks (or during the late-round `>= 60 s` window when a full training task can no longer start) lease short `verify_delta` jobs.

![Protocol Architecture & Consensus State Machine](images/fig2_broker_architecture.png)

1. **Zero-Wait Trainer Release & CPU Pre-Filter:** `adaptive_solo` trainers upload and immediately start their next task. Existing CPU stats (`evaluate_solo_stats`) still reject NaN, zero, blown-norm (`>4×`), and anti-aligned deltas at zero download egress.
2. **Anonymized `BVD1` Binary Stream:** `GET /fl/verify/delta/<job_id>` strips uploader key/IP metadata, binds to an active lease, and enforces `deltaSha256` integrity across `SPK3`/`SPK2`/`SPK1`/dense + sparse Engram BF16 payloads.
3. **HMAC-Salted Per-Revision Eval & LRU Caching:** Each Hugging Face revision gets 8 deterministic held-out windows via `HMAC-SHA256(secret, revision || modelVersion)` (excluding the trainer's chunk), letting brokers cache `baseLosses` per revision (`2.0×` eval speedup measured in Rust E2E: `1.6 s -> 0.8 s`). Four stratified post-upload probe windows from the trainer's own shard (`trainEval`) are logged as shadow `ΔL_train` telemetry.
4. **Isolation & Hardware-Agnostic Paired Gate:** Brokers must have a different `client_key`, `user_id`, and `IP` from the trainer and prior voters, `VRAM >= 3.5 GiB`, `byzantine_flags == 0`, and a `60 s` cooldown. `CanaryStore` checks `baseLosses` against the per-revision median (`tol = 0.15`, ban after 3 mismatches). Surviving reports are judged via `solo_check.judge_paired`:
   ```text
   Accept  <=>  mean(L_cand - L_base) <= max(1e-4, 3 * SE, bf16_band = 0.005)
   ```
   Running base and candidate on the *same* broker GPU cancels CUDA/ROCm/Vulkan/Metal/BF16/FP16 drift. A 1st `accept` merges immediately; a 1st `reject` requires an independent 2nd broker (and 3rd tie-breaker on 1–1) before discarding or resetting the trainer's solo streak.

---

## 3. Empirical Adversarial Evaluation & Threat Model

Measured via [`bench_broker_verify.py`](bench_broker_verify.py) on a converged scaled `CrowdV17` model (`996,784` params, GQA + Gated DeltaNet + Looped Core + Engram, `SPK2` 6.25%, exact `adaptive_replication.evaluate_solo_stats` and `solo_check.judge_paired(bf16_band=0.005)`):

![Empirical Adversarial Separation](images/fig3_adversarial_separation.png)

| Candidate Scenario | CPU `v3.42` | `normR` | `pCos` | `fCos` | `ΔL_ho` | Margin | Broker Gate | `ΔL_train` | `tr − ho` |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| Honest 32 opt-steps (SPK2) | PASS | 1.00 | 1.00 | +0.222 | −0.09175 | 0.01380 | **ACCEPT** | −0.18971 | **−0.09796** |
| Honest 64 opt-steps (SPK2) | PASS | 1.06 | 1.00 | +0.249 | −0.14544 | 0.02399 | **ACCEPT** | −0.29751 | **−0.15207** |
| Lazy 0-step (zero delta) | REJ (`0`) | 0.00 | 0.00 | +0.000 | +0.00000 | 0.00500 | ACCEPT *(blocked by CPU)* | +0.00000 | +0.00000 |
| Stealth norm+cos noise (2.5×) | PASS | 2.50 | 1.00 | +0.079 | −0.00555 | 0.00706 | ACCEPT | −0.01765 | −0.01210 |
| **CPU-evading noise (3.5×)** | **PASS** *(bypassed!)* | **3.50** | **1.00** | **+0.029** | **+0.02408** | 0.00977 | **REJECT (2.5×)** | +0.02394 | −0.00014 |
| **CPU-evading anti-grad (2.0×)** | **PASS** *(bypassed!)* | **2.00** | **1.00** | **+0.046** | **+0.18796** | 0.02195 | **REJECT (8.6×)** | +0.31267 | +0.12471 |
| Subtle poison (1.5×) | REJ (`fCos`) | — | — | −0.112 | +0.17201 | 0.01914 | **REJECT (9.0×)** | +0.27519 | +0.10317 |
| Free-rider other-shard replay | PASS | 1.17 | 1.00 | +0.765 | −0.08315 | 0.01691 | ACCEPT | −0.10484 | −0.02170 |
| Sign-flip poison (−2×) | REJ (`fCos`) | — | — | −0.222 | +0.27113 | 0.02760 | **REJECT (9.8×)** | +0.39981 | +0.12869 |
| Blown-LR / overfit (8×) | REJ (`norm`) | 8.02 | — | +0.222 | +0.20274 | 0.06883 | **REJECT (2.9×)** | −0.44105 | −0.64379 |

![Security & Bandwidth Economics](images/fig4_security_economics.png)

### Honest Scale Caveats & Trade-Offs

- **1M proxy vs. 661M live signal:** On live `661M` `Crowd-v1.7`, PR `#184` measured a single 1,000-step SPK3 update shifting 8-window held-out loss by only `+0.00006` (`3σ ≈ 0.0039`). Thus `judge_paired()` is strictly a **non-regression / anti-poisoning gate**—it blocks harmful updates, not non-harmful free-riders. That is why `ΔL_train` is logged as shadow telemetry until calibrated at `661M` and why a **5–10% paired spot-check floor** stays mandatory (`10%` catches a repeating free-rider with `90%` probability within `22` tasks and `99%` within `44`).
- **Coordinator egress:** Direct VPS streaming of `~98 MiB` `BVD1` deltas costs `~3.3 TiB/mo` at unchanged `min_rate=0.25` and `4.9–5.8 TiB/mo` at 47 GPUs after tuning `min_rate=0.05–0.10` (or `$0` VPS egress via `OBJECT_STORE` / Cloudflare R2 offload).
- **Rubber-stamp brokers:** `CanaryStore` stops brokers from inventing `baseLosses`, but a broker that runs `baseLosses` once and echoes `candLosses = baseLosses` can rubber-stamp without applying deltas. Random leasing + `60 s` cooldown prevents targeted collusion unless an attacker controls a large fleet fraction; a small follow-up adding `1–2%` synthetic poisoned *honeypot* deltas closes this completely.

---

## Reproducing the Benchmark

Check out the companion Draft PR branches for `CrowdGPT-Server#193` and `CrowdGPT#573`, then run:

```bash
python bench_broker_verify.py \
  --server-src /path/to/CrowdGPT-Server/src \
  --client-root /path/to/CrowdGPT
```
