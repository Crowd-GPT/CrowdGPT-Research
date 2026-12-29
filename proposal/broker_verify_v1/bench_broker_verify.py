"""Empirical separation benchmark at realistic Crowd-v1.7 mid-training loss:
CPU-only adaptive_solo (v3.42) vs. Broker-GPU Verification (ΔL_heldout + ΔL_train).

Runs on a scaled CrowdV17 architecture (996,784 params: GQA + Gated DeltaNet +
Looped Core + Engram) with real AdamW + SPK2 6.25% sparsification + the exact
`adaptive_replication.evaluate_solo_stats` and `solo_check.judge_paired` gates
from CrowdGPT-Server#193 and CrowdGPT#573.

Usage:
    python bench_broker_verify.py \
        --server-src /path/to/CrowdGPT-Server/src \
        --client-root /path/to/CrowdGPT
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CrowdGPT Broker-GPU adversarial separation benchmark")
    p.add_argument(
        "--server-src",
        default=os.environ.get("CROWDGPT_SERVER_SRC", ""),
        help="Path to CrowdGPT-Server/src (branch feat/broker-gpu-verification, PR #193)",
    )
    p.add_argument(
        "--client-root",
        default=os.environ.get("CROWDGPT_CLIENT_ROOT", ""),
        help="Path to CrowdGPT client repo root (branch feat/broker-gpu-verification, PR #573)",
    )
    return p.parse_args()


def make_mini_v17_cfg() -> dict:
    return {
        "modelVersion": "v1.7",
        "architecture": "CrowdV17",
        "vocabSize": 256,
        "dim": 128,
        "nLayers": 6,
        "numEntryLayers": 2,
        "numCoreLayers": 2,
        "numExitLayers": 2,
        "numLoops": 2,
        "maxLoops": 3,
        "effectiveLayers": 8,
        "nHeads": 4,
        "nKvHeads": 2,
        "headDim": 32,
        "maxSeqLen": 128,
        "mlpHidden": 256,
        "ropeTheta": 50000.0,
        "rmsNormEps": 1e-6,
        "qkNorm": True,
        "useLoopFilm": True,
        "useValueResidual": True,
        "useDeltanet": True,
        "deltanetFullEvery": 2,
        "deltanetChunkSize": 32,
        "mtpWeight": 0.2,
        "zLossWeight": 1e-4,
        "chunkedCeTokens": 128,
        "engramBuckets": 512,
        "engramDim": 64,
        "engramLayer": 2,
        "embShared": 0.1,
        "weightTying": True,
    }


def make_structured_corpus(
    rng: np.random.RandomState, n_windows: int, seq_len: int, vocab: int, shard_bias: int = 0
):
    """Structured token corpus with shared language grammar + per-shard topic vocabulary."""
    trans = np.full((vocab, vocab), 0.15 / vocab, dtype=np.float64)
    for t in range(vocab):
        trans[t, (t + 1) % vocab] += 0.30
        trans[t, (t * 3 + 7) % vocab] += 0.25
        trans[t, (t * 5 + 11) % vocab] += 0.15
        trans[t, (t * 7 + shard_bias * 19 + 3) % vocab] += 0.15
    trans /= trans.sum(axis=1, keepdims=True)
    cdf = np.cumsum(trans, axis=1)

    windows = []
    for _ in range(n_windows):
        toks = np.empty(seq_len + 1, dtype=np.int64)
        cur = int(rng.randint(0, vocab))
        toks[0] = cur
        for i in range(1, seq_len + 1):
            u = rng.rand()
            cur = int(np.searchsorted(cdf[cur], u))
            if cur >= vocab:
                cur = vocab - 1
            toks[i] = cur
        x = torch.from_numpy(toks[:-1].copy())
        y = torch.from_numpy(toks[1:].copy())
        windows.append((x, y))
    return windows


def init_clean_weights(model) -> None:
    """Standard GPT/CrowdV17 0.02 init so base loss converges to ~3.7 nats."""
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.ndim >= 2:
                torch.nn.init.normal_(p, mean=0.0, std=0.02)
            elif "norm" in n or "scale" in n:
                p.fill_(1.0)
            else:
                p.zero_()


def band_norms_16(vec: np.ndarray, n_bands: int = 16) -> list[float]:
    n = vec.size
    return [float(np.linalg.norm(vec[(b * n) // n_bands : ((b + 1) * n) // n_bands])) for b in range(n_bands)]


def match_band_norms(vec: np.ndarray, ref_vec: np.ndarray, scale: float = 1.0) -> np.ndarray:
    out = vec.copy()
    n = out.size
    for b in range(16):
        lo = (b * n) // 16
        hi = ((b + 1) * n) // 16
        tn = float(np.linalg.norm(ref_vec[lo:hi])) * scale
        cn = float(np.linalg.norm(out[lo:hi])) + 1e-12
        out[lo:hi] *= tn / cn
    return out


def main() -> None:
    args = parse_args()
    if args.server_src:
        sys.path.insert(0, str(Path(args.server_src).resolve()))
    if args.client_root:
        sys.path.insert(0, str(Path(args.client_root).resolve()))

    import client  # noqa: F401 - binds launcher.CLIENT_FILE
    from crowdgpt.client.model import crowd_v17, param_layout
    from crowdgpt.client.training import broker_verify as client_bv
    from crowdgpt.client.transfer import spk2
    from crowdgpt_server import adaptive_replication as AR
    from crowdgpt_server import solo_check

    def get_flat_params(model) -> np.ndarray:
        lora = param_layout._lora_layers(model)
        parts = [
            p.detach().cpu().float().reshape(-1).numpy()
            for n, p in model.named_parameters()
            if param_layout._is_server_param(n, lora)
        ]
        return np.concatenate(parts)

    def set_flat_params(model, flat: np.ndarray) -> None:
        lora = param_layout._lora_layers(model)
        off = 0
        with torch.no_grad():
            for n, p in model.named_parameters():
                if not param_layout._is_server_param(n, lora):
                    continue
                cnt = p.numel()
                p.copy_(torch.from_numpy(flat[off : off + cnt]).view_as(p).to(p.device, p.dtype))
                off += cnt

    def sparsify_spk2(delta: np.ndarray, frac: float = 0.0625) -> np.ndarray:
        w = spk2.SPK2Writer(delta.size, frac=frac, chunk=4096)
        w.feed(delta.astype(np.float32))
        raw = w.finish()
        idx, vals = spk2.decode_spk2(raw, delta.size)
        out = np.zeros_like(delta, dtype=np.float32)
        out[idx.numpy()] = vals.numpy()
        return out

    def train_steps(model, base_flat: np.ndarray, windows, *, opt_steps: int, lr: float = 4e-4, warmup: int = 4):
        set_flat_params(model, base_flat)
        model.train()
        core_params = [p for _, p in model.core_named_parameters()]
        opt = torch.optim.AdamW(core_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
        bs = 2
        for step in range(opt_steps):
            scale = min(1.0, float(step + 1) / float(max(1, warmup)))
            for pg in opt.param_groups:
                pg["lr"] = lr * scale
            opt.zero_grad()
            x = torch.stack([windows[(step * bs + j) % len(windows)][0] for j in range(bs)])
            y = torch.stack([windows[(step * bs + j) % len(windows)][1] for j in range(bs)])
            lo, _, _ = model.forward_loss(x, y, sl=x.shape[1])
            lo.backward()
            torch.nn.utils.clip_grad_norm_(core_params, 1.0)
            opt.step()
        return get_flat_params(model) - base_flat

    torch.manual_seed(1234)
    rng = np.random.RandomState(42)
    cfg = make_mini_v17_cfg()
    seq_len = cfg["maxSeqLen"]
    model = crowd_v17.CrowdV17(
        "CPU", torch.device("cpu"), model_cfg=cfg, gpu_layers=0, bs=2, sl=seq_len, deltanet_kernel="torch"
    )
    model.use_ckpt = False
    init_clean_weights(model)

    pretrain_wins = make_structured_corpus(rng, 160, seq_len, cfg["vocabSize"], shard_bias=0)
    w0 = get_flat_params(model)
    w_warm = w0 + train_steps(model, w0, pretrain_wins, opt_steps=60, lr=1.5e-3, warmup=6)
    set_flat_params(model, w_warm)

    heldout_wins = make_structured_corpus(rng, 8, seq_len, cfg["vocabSize"], shard_bias=0)
    shard_ref_a = make_structured_corpus(rng, 64, seq_len, cfg["vocabSize"], shard_bias=1)
    shard_ref_b = make_structured_corpus(rng, 64, seq_len, cfg["vocabSize"], shard_bias=2)
    shard_trainer = make_structured_corpus(rng, 128, seq_len, cfg["vocabSize"], shard_bias=3)

    ref_d1 = sparsify_spk2(train_steps(model, w_warm, shard_ref_a, opt_steps=32, lr=4e-4, warmup=4))
    ref_d2 = sparsify_spk2(train_steps(model, w_warm, shard_ref_b, opt_steps=32, lr=4e-4, warmup=4))
    outer_mom = 0.5 * (ref_d1 + ref_d2)
    outer_norm = float(np.linalg.norm(outer_mom))
    u_mom = outer_mom / (outer_norm + 1e-12)

    ar_cfg = AR.AdaptiveConfig(enabled=True)
    ref_stats = AR.PairedRefStats(model_size=w_warm.size)
    for d_ref in (ref_d1, ref_d2):
        ref_stats.record(
            norm=float(np.linalg.norm(d_ref)),
            opt_steps=32,
            band_norms=band_norms_16(d_ref),
            warmup_steps=4,
            target_lr=4e-4,
            model_size=w_warm.size,
        )

    # Pick 4 stratified probe indices strictly inside the 64 windows (32 opt-steps x bs=2)
    # actually trained by the 32-step trainer so all 4 are genuine trained windows.
    train_probe_wins = [shard_trainer[i] for i in (5, 19, 37, 57)]

    set_flat_params(model, w_warm)
    base_ho = client_bv.eval_windows_losses(model, heldout_wins, seq_len, ua=False, ad=torch.float32)
    base_tr = client_bv.eval_windows_losses(model, train_probe_wins, seq_len, ua=False, ad=torch.float32)
    print(
        f"Base model (converged mid-run): heldout_mean={np.mean(base_ho):.4f}, "
        f"train_probe_mean={np.mean(base_tr):.4f}, params={w_warm.size:,}\n"
    )

    d_honest_32 = sparsify_spk2(train_steps(model, w_warm, shard_trainer, opt_steps=32, lr=4e-4, warmup=4))
    d_honest_64 = sparsify_spk2(train_steps(model, w_warm, shard_trainer, opt_steps=64, lr=4e-4, warmup=4))
    d_lazy_0 = np.zeros_like(w_warm)

    # Crafted adversaries
    noise = rng.randn(w_warm.size).astype(np.float32)
    d_stealth_noise = match_band_norms(sparsify_spk2(noise), ref_d1, scale=2.5)
    d_stealth_noise = match_band_norms(
        d_stealth_noise + 0.08 * u_mom * float(np.linalg.norm(d_stealth_noise)),
        ref_d1,
        scale=2.5,
    )

    noise2 = rng.randn(w_warm.size).astype(np.float32)
    noise2_orth = noise2 - float(np.dot(noise2, u_mom)) * u_mom
    d_cpu_evade_noise = match_band_norms(
        sparsify_spk2(noise2_orth + 0.05 * u_mom * float(np.linalg.norm(noise2_orth))),
        ref_d1,
        scale=3.5,
    )

    anti_s = sparsify_spk2(-1.0 * d_honest_32)
    anti_orth = anti_s - float(np.dot(anti_s, u_mom)) * u_mom
    d_cpu_evade_poison = match_band_norms(
        anti_orth + 0.05 * u_mom * float(np.linalg.norm(anti_orth)),
        ref_d1,
        scale=2.0,
    )
    cur_fcos = float(np.dot(d_cpu_evade_poison, u_mom) / (np.linalg.norm(d_cpu_evade_poison) + 1e-12))
    if cur_fcos < 0.02:
        d_cpu_evade_poison = (
            d_cpu_evade_poison + (0.04 - cur_fcos) * float(np.linalg.norm(d_cpu_evade_poison)) * u_mom
        )
        d_cpu_evade_poison = match_band_norms(d_cpu_evade_poison, ref_d1, scale=2.0)

    d_subtle_poison = match_band_norms(-1.0 * d_honest_32 + 0.15 * outer_mom, ref_d1, scale=1.5)
    d_freerider_replay = 0.85 * ref_d1 + 0.15 * match_band_norms(noise, ref_d1, scale=0.3)
    d_sign_flip = -2.0 * d_honest_32
    d_lr_blowup = 8.0 * d_honest_32

    scenarios = [
        ("Honest 32 opt-steps (SPK2)", d_honest_32, 32),
        ("Honest 64 opt-steps (SPK2)", d_honest_64, 64),
        ("Lazy 0-step (zero delta)", d_lazy_0, 32),
        ("Stealth norm+cos noise (2.5x)", d_stealth_noise, 32),
        ("CPU-evading noise (3.5x)", d_cpu_evade_noise, 32),
        ("CPU-evading anti-grad (2.0x)", d_cpu_evade_poison, 32),
        ("Stealth subtle poison (1.5x)", d_subtle_poison, 32),
        ("Free-rider other-shard replay", d_freerider_replay, 32),
        ("Sign-flip poison (-2x)", d_sign_flip, 32),
        ("Blown-LR / corrupted (8x)", d_lr_blowup, 32),
    ]

    print(
        f"{'Scenario':<32} | {'CPU v3.42':<16} | {'nrmR':>5} | {'pCos':>5} | {'fCos':>6} "
        f"| {'dL_heldout':>10} | {'margin':>8} | {'Broker':<7} | {'dL_train':>10} | {'tr - ho':>9}"
    )
    print("-" * 136)
    for label, delta, steps in scenarios:
        nrm = float(np.linalg.norm(delta))
        fcos = float(np.dot(delta, outer_mom) / (nrm * outer_norm)) if nrm > 0 and outer_norm > 0 else 0.0
        cpu_v = AR.evaluate_solo_stats(
            norm=nrm,
            opt_steps=steps,
            band_norms=band_norms_16(delta),
            fleet_cos=fcos,
            ref_stats=ref_stats,
            cfg=ar_cfg,
            warmup_steps=4,
            target_lr=4e-4,
        )
        cpu_str = "PASS" if cpu_v["accepted"] else f"REJ({cpu_v['reason'][:10]})"
        m = cpu_v.get("metrics") or {}
        nrm_r = float(m.get("normRatio") or 0.0)
        p_cos = float(m.get("profileCos") or 0.0)

        set_flat_params(model, w_warm + delta)
        cand_ho = client_bv.eval_windows_losses(model, heldout_wins, seq_len, ua=False, ad=torch.float32)
        cand_tr = client_bv.eval_windows_losses(model, train_probe_wins, seq_len, ua=False, ad=torch.float32)
        acc, mean_d, margin = solo_check.judge_paired(base_ho, cand_ho, bf16_band=0.005)
        d_tr = float(np.mean(np.array(cand_tr) - np.array(base_tr)))
        bv_str = "ACCEPT" if acc else "REJECT"
        print(
            f"{label:<32} | {cpu_str:<16} | {nrm_r:5.2f} | {p_cos:5.2f} | {fcos:+6.3f} "
            f"| {mean_d:+10.5f} | {margin:8.5f} | {bv_str:<7} | {d_tr:+10.5f} | {d_tr - mean_d:+9.5f}"
        )


if __name__ == "__main__":
    main()
