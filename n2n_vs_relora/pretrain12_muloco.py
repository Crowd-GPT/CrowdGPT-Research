"""Replay heterogeneous MuLoCo workers on one CUDA GPU with dense NVFP4."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
import time

import numpy as np
import torch
from torch.nn.functional import pad
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor

from pilot12 import GPT, Linear, T
from pretrain12 import evaluate, train_step
from pretrain12_inner_optim import build_inner


BLOCK_SIZE = 16
PACK_HEADER = struct.Struct("<If")
POLICIES = ("fresh", "decay")
# (training tokens/s, uplink Mbit/s)
WORKERS = ((40_000, 100), (15_000, 40), (8_000, 12))


def packet_size(count):
    padded = count + (-count % BLOCK_SIZE)
    return PACK_HEADER.size + padded // 2 + padded // BLOCK_SIZE


@torch.no_grad()
def pack_delta(delta):
    """Pack the same E2M1 values and E4M3 scales used by edu_packets.py."""
    count = delta.numel()
    values = pad(delta, (0, -count % BLOCK_SIZE)).view(-1, BLOCK_SIZE)
    scale = values.abs().amax().clamp_min(1e-20) / (448 * 6)
    quantized = NVFP4Tensor.to_nvfp4(values, per_tensor_scale=scale)
    codes = quantized.qdata.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    scales = quantized.scale.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    return PACK_HEADER.pack(count, scale.item()) + codes + scales


@torch.no_grad()
def unpack_delta(packet, count, device):
    """Reconstruct FP32 values from the serialized bytes alone."""
    if len(packet) != packet_size(count):
        raise ValueError("NVFP4 packet size or element count does not match the model")
    packet_count, scale = PACK_HEADER.unpack_from(packet)
    if packet_count != count:
        raise ValueError("NVFP4 packet element count does not match the model")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid NVFP4 tensor scale")
    blocks = math.ceil(count / BLOCK_SIZE)
    split = PACK_HEADER.size + blocks * BLOCK_SIZE // 2
    raw = torch.frombuffer(bytearray(packet[PACK_HEADER.size:]), dtype=torch.uint8).to(device)
    codes = raw[:split - PACK_HEADER.size].view(-1, BLOCK_SIZE // 2)
    scales = raw[split - PACK_HEADER.size:].view(torch.float8_e4m3fn).view(-1, 1)
    quantized = NVFP4Tensor(codes, scales, BLOCK_SIZE, torch.float32,
                            torch.tensor(scale, device=device, dtype=torch.float32))
    return quantized.dequantize(torch.float32).flatten()[:count]


@dataclass(frozen=True)
class Task:
    worker: int
    start_window: int
    delivery_window: int
    first_step: int
    steps: int
    finish_seconds: float


def schedule(windows, interval, batch_tokens, payload_bytes):
    """Assign new work at window boundaries and share the trace across policies."""
    tasks = []
    next_start = [1] * len(WORKERS)
    first_step = 0
    for window in range(1, windows + 1):
        for worker, (tokens_per_second, mbps) in enumerate(WORKERS):
            if window < next_start[worker]:
                continue
            upload_seconds = 8 * payload_bytes / (mbps * 1_000_000)
            fit = math.floor((interval - upload_seconds) * tokens_per_second / batch_tokens)
            steps = min(8, max(2, fit))
            duration = steps * batch_tokens / tokens_per_second + upload_seconds
            delivery_window = window - 1 + math.ceil(duration / interval)
            finish = (window - 1) * interval + duration
            tasks.append(Task(worker, window, delivery_window, first_step, steps, finish))
            next_start[worker] = delivery_window + 1
            first_step += steps
    return tasks


def token_windows(path, count):
    tokens = np.fromfile(path, dtype="<u2", count=count * T + 1)
    if len(tokens) != count * T + 1 or tokens.max() >= 4096:
        raise ValueError(f"{path} must contain at least {count * T + 1} tokens from the 4096-token vocabulary")
    return torch.from_numpy(tokens.astype(np.int64)).to("cuda").unfold(0, T + 1, T)


def submit(task, snapshot, parameters, hidden, model, batches, windows):
    # The endpoint delta is always relative to this worker's original parent.
    vector_to_parameters(snapshot.clone(), parameters)
    optimizer = build_inner("muon", parameters, hidden)
    for batch in batches[task.first_step:task.first_step + task.steps]:
        train_step(model, parameters, optimizer, batch, task.start_window - 1,
                   windows, peak_lr=1.0, warmup_steps=min(4, windows))
    delta = parameters_to_vector(parameters).detach() - snapshot
    return pack_delta(delta)


def run(args, seed, policy, train, validation, tasks):
    torch.manual_seed(seed)
    model = GPT().cuda()
    parameters = list(model.parameters())
    hidden = [module.w for module in model.modules() if isinstance(module, Linear)]
    outer = torch.optim.SGD(parameters, lr=0.5, momentum=0.7, nesterov=True, foreach=True)
    parent = parameters_to_vector(parameters).detach()
    count = parent.numel()
    version = 0
    pending = {}
    delivered = accepted = uploaded = 0
    batch_tokens = args.batch_tokens
    batch_size = batch_tokens // T
    batches = train.view(-1, batch_size, T + 1)
    started = time.perf_counter()
    initial = evaluate(model, validation)
    first_target = None
    if args.target_ce is not None and initial <= args.target_ce:
        first_target = dict(window=0, modeled_seconds=0, upload_bytes=0)

    def record(window, ce, arrivals):
        row = {
            "seed": seed, "policy": policy, "window": window, "outer_updates": version,
            "modeled_seconds": window * args.window_seconds,
            "serial_seconds": time.perf_counter() - started,
            "validation_ce": ce, "delivered_tokens": delivered, "accepted_tokens": accepted,
            "rejected_tokens": delivered - accepted, "upload_bytes": uploaded,
            "pending_tasks": len(pending), "arrivals": arrivals, "first_target": first_target,
        }
        if window == 0:
            row.update(window_seconds=args.window_seconds, batch_tokens=batch_tokens,
                       lag_limit=lag_limit, target_ce=args.target_ce, workers=WORKERS,
                       packet_bytes=packet_size(count))
        print(json.dumps(row, allow_nan=False), flush=True)

    lag_limit = 0 if policy == "fresh" else args.max_lag
    record(0, initial, [])
    for window in range(1, args.windows + 1):
        for task in tasks:
            if task.start_window == window:
                pending[task] = (version, parent)
        arrivals = sorted((task for task in pending if task.delivery_window == window),
                          key=lambda task: (task.finish_seconds, task.worker))
        has_fresh = any(pending[task][0] == version for task in arrivals)
        aggregate = torch.zeros_like(parent)
        weight_sum = 0.0
        details = []
        for task in arrivals:
            parent_version, snapshot = pending.pop(task)
            packet = submit(task, snapshot, parameters, hidden, model, batches, args.windows)
            size = len(packet)
            lag = version - parent_version
            tokens = task.steps * batch_tokens
            delivered += tokens
            uploaded += size
            weight = tokens / (1 + lag) if has_fresh and lag <= lag_limit else 0.0
            if weight:
                decoded = unpack_delta(packet, count, parent.device)
                aggregate.add_(decoded, alpha=weight)
                weight_sum += weight
                accepted += tokens
            details.append(dict(worker=task.worker, steps=task.steps, tokens=tokens, lag=lag,
                                parent_version=parent_version, weight=weight, upload_bytes=size,
                                finish_seconds=task.finish_seconds))
        # Pending tasks keep references to immutable round parents.
        vector_to_parameters(parent.clone(), parameters)
        if weight_sum:
            gradient = aggregate.mul_(-1 / weight_sum)
            offset = 0
            for parameter in parameters:
                parameter.grad = gradient[offset:offset + parameter.numel()].view_as(parameter)
                offset += parameter.numel()
            outer.step()
            parent = parameters_to_vector(parameters).detach()
            version += 1
        ce = evaluate(model, validation)
        if first_target is None and args.target_ce is not None and ce <= args.target_ce:
            first_target = dict(window=window, modeled_seconds=window * args.window_seconds,
                                upload_bytes=uploaded)
        record(window, ce, details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--windows", type=int, default=24)
    parser.add_argument("--window-seconds", type=float, default=2.0)
    parser.add_argument("--batch-tokens", type=int, default=2048)
    parser.add_argument("--validation-windows", type=int, default=512)
    parser.add_argument("--max-lag", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=(17, 42))
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES)
    parser.add_argument("--target-ce", type=float)
    args = parser.parse_args()
    if (args.windows < 1 or not math.isfinite(args.window_seconds) or args.window_seconds <= 0
            or args.batch_tokens < T or args.batch_tokens % T
            or args.validation_windows < 64 or args.validation_windows % 64
            or args.max_lag < 0 or (args.target_ce is not None and not math.isfinite(args.target_ce))):
        parser.error("Use positive sizes, batch tokens divisible by 128, "
                     "validation windows divisible by 64, and nonnegative lag")
    if not torch.cuda.is_available():
        parser.error("CUDA PyTorch is required")
    count = sum(parameter.numel() for parameter in GPT().parameters())
    tasks = schedule(args.windows, args.window_seconds, args.batch_tokens, packet_size(count))
    delivered_steps = max((task.first_step + task.steps for task in tasks
                           if task.delivery_window <= args.windows), default=0)
    if not delivered_steps:
        parser.error("No work can finish in the supplied replay duration")
    train = token_windows(args.data_dir / "train.bin", delivered_steps * args.batch_tokens // T)
    validation = token_windows(args.data_dir / "val.bin", args.validation_windows)
    for seed in args.seeds:
        for policy in args.policies:
            run(args, seed, policy, train, validation, tasks)


if __name__ == "__main__":
    main()
