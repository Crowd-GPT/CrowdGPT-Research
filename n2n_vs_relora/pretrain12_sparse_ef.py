"""Measure the effect of worker residual loss in three sparse 12M training rules."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from pilot12 import GPT, T, data
from pretrain12 import evaluate, learning_rate, log, optimizer, train_step


WORKERS = 4
LOCAL_STEPS = 4
LOCAL_TOKENS = 2048
ROUND_TOKENS = WORKERS * LOCAL_STEPS * LOCAL_TOKENS
CHUNK = 4096
DENSITY = 1 / 32
WARMUP = 4
METHODS = ("sparse-grad", "sparseloco", "crowdgpt")
POLICIES = ("keep", "reset-once", "reset-8", "reset-2", "reset-all")


def split_magnitudes(magnitude, mask):
    count = mask.sum(1, keepdim=True)
    total = (magnitude * mask).sum(1, keepdim=True)
    mean = total / count.clamp_min(1)
    threshold = mean
    for _ in range(3):
        high = mask & (magnitude >= threshold)
        high_count = high.sum(1, keepdim=True)
        high_sum = (magnitude * high).sum(1, keepdim=True)
        low_count = count - high_count
        valid = (high_count > 0) & (low_count > 0)
        midpoint = 0.5 * (high_sum / high_count.clamp_min(1)
                          + (total - high_sum) / low_count.clamp_min(1))
        threshold = torch.where(valid, midpoint, threshold)
    high = mask & (magnitude >= threshold)
    high_count = high.sum(1, keepdim=True)
    high_sum = (magnitude * high).sum(1, keepdim=True)
    low_count = count - high_count
    large = torch.where(high_count > 0, high_sum / high_count.clamp_min(1), mean)
    small = torch.where(low_count > 0, (total - high_sum) / low_count.clamp_min(1), mean)
    return torch.where(high, large, small)


def quantize_selected(values):
    negative = values < 0
    magnitude = values.abs()
    signed = torch.where(negative, -split_magnitudes(magnitude, negative),
                         split_magnitudes(magnitude, ~negative))
    center = values.mean(1, keepdim=True)
    width = 3 * values.std(1, correction=0, keepdim=True)
    codes = (values >= center - width).long() + (values >= center).long() + (values >= center + width).long()
    bins = codes.unsqueeze(-1) == torch.arange(4, device=values.device)
    centroids = (values.unsqueeze(-1) * bins).sum(1) / bins.sum(1).clamp_min(1)
    statistical = centroids.gather(1, codes)
    single_sign = negative.all(1, keepdim=True) | (~negative).all(1, keepdim=True)
    return torch.where(single_sign, statistical, signed).half().float()


@torch.no_grad()
def decode_spk2(delta):
    """Simulate decoded SPK2 values and count its packed wire bytes."""
    full_size = (delta.numel() // CHUNK) * CHUNK
    full, tail = delta.split((full_size, delta.numel() - full_size))
    decoded = []
    wire_bytes = 24
    for blocks in (full.reshape(-1, CHUNK), tail.unsqueeze(0)):
        if not blocks.numel():
            continue
        count = max(1, round(blocks.shape[1] * DENSITY))
        indices = blocks.abs().topk(count, dim=1, sorted=False).indices
        values = quantize_selected(blocks.gather(1, indices))
        decoded.append(torch.zeros_like(blocks).scatter_(1, indices, values).flatten())
        wire_bytes += len(blocks) * (2 * count + (count + 3) // 4 + 8)
    return torch.cat(decoded), wire_bytes


def reset_workers(policy, completed_rounds, rounds):
    if not completed_rounds or policy == "keep":
        return ()
    if policy == "reset-all":
        return tuple(range(WORKERS))
    if policy == "reset-once":
        return (0,) if completed_rounds == rounds // 2 else ()
    period = int(policy.split("-")[1])
    return ((completed_rounds // period - 1) % WORKERS,) if completed_rounds % period == 0 else ()


def run(method, policy, seed, rounds):
    torch.manual_seed(seed)
    model = GPT().cuda()
    parameters = list(model.parameters())
    gradients = method == "sparse-grad"
    decay = 0.95 if method == "sparseloco" else 1.0
    residual_type = torch.float16 if method == "crowdgpt" else torch.float32
    sizes = [p.numel() for p in parameters]
    residual = [parameters[0].new_zeros(sum(sizes), dtype=residual_type) for _ in range(WORKERS)]
    if gradients:
        outer = optimizer(parameters)
    elif method == "sparseloco":
        outer = torch.optim.SGD(parameters, lr=0.8, foreach=True)
    else:
        outer = torch.optim.SGD([
            {"params": [model.token.w], "momentum": 0.0, "nesterov": False},
            {"params": [p for p in parameters if p is not model.token.w]},
        ], lr=0.7, momentum=0.5, nesterov=True, foreach=True)
    validation = data("val", 512)
    stream = data("train", rounds * ROUND_TOKENS // T).reshape(
        rounds, LOCAL_STEPS, WORKERS, LOCAL_TOKENS // T, T + 1
    )
    meta = dict(method=method, policy=policy, seed=seed, workers=WORKERS, rounds=rounds,
                round_tokens=ROUND_TOKENS, density=DENSITY, ef_decay=decay,
                ef_storage=str(residual_type), peak_lr=0.003 if gradients else 0.001)
    upload_bytes = resets = 0
    dropped_l2 = 0.0
    log(**meta, round=0, tokens=0, val=evaluate(model, validation), upload_bytes=0,
        resets=0, dropped_l2=0, reset_workers=[])
    for index, group in enumerate(stream):
        replaced = reset_workers(policy, index, rounds)
        for worker in replaced:
            dropped_l2 += residual[worker].float().norm().item()
            residual[worker].zero_()
        resets += len(replaced)
        parent = parameters_to_vector(parameters).detach()
        aggregate = torch.zeros_like(parent)
        for worker in range(WORKERS):
            if gradients:
                outer.zero_grad(set_to_none=True)
                batch = group[:, worker].flatten(0, 1)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(batch)
                loss.backward()
                update = parameters_to_vector([p.grad for p in parameters]).detach()
            else:
                vector_to_parameters(parent.clone(), parameters)
                inner = optimizer(parameters)
                for step in range(LOCAL_STEPS):
                    train_step(model, parameters, inner, group[step, worker], index * LOCAL_STEPS + step,
                               rounds * LOCAL_STEPS, meta["peak_lr"], WARMUP * LOCAL_STEPS)
                update = parent - parameters_to_vector(parameters).detach()
            corrected = update
            if index >= WARMUP:
                corrected = update + decay * residual[worker].float()
            sent, nbytes = decode_spk2(corrected)
            if index >= WARMUP:
                residual[worker].copy_(corrected - sent)
            aggregate.add_(sent, alpha=1 / WORKERS)
            upload_bytes += nbytes
        if gradients:
            outer.param_groups[0]["lr"] = learning_rate(index, rounds, meta["peak_lr"], WARMUP)
        else:
            vector_to_parameters(parent, parameters)
        for p, g in zip(parameters, aggregate.split(sizes)):
            p.grad = g.view_as(p)
        if gradients:
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        outer.step()
        log(**meta, round=index + 1, tokens=(index + 1) * ROUND_TOKENS,
            val=evaluate(model, validation), upload_bytes=upload_bytes, resets=resets,
            dropped_l2=dropped_l2, reset_workers=replaced)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=64)
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES)
    parser.add_argument("--seeds", nargs="+", type=int, default=(17, 42))
    parser.add_argument("--trial", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.trial:
        os.chdir(args.data_dir)
        run(args.methods[0], args.policies[0], args.seeds[0], args.rounds)
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)

    def launch(trial):
        method, policy, seed = trial
        path = args.output_dir / f"{method}-{policy}-s{seed}.jsonl"
        command = [
            sys.executable, str(Path(__file__).resolve()), "--trial",
            "--data-dir", str(args.data_dir.resolve()), "--output-dir", str(args.output_dir),
            "--rounds", str(args.rounds), "--methods", method, "--policies", policy, "--seeds", str(seed),
        ]
        with path.open("w") as out:
            subprocess.run(command, stdout=out, check=True)
        print(f"Completed {path.stem}", flush=True)

    trials = [(method, policy, seed) for policy in args.policies for method in args.methods for seed in args.seeds]
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        list(pool.map(launch, trials))


if __name__ == "__main__":
    main()
