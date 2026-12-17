"""From-scratch 12M baselines and sequential DiLoCo worker simulation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from pilot12 import GPT, Linear, T, Weight, data
from fixed_a12 import setup, trainable
from pretrain12_inner_optim import InnerOptimizer, PEAK_LR, build_inner, optimizer_matrix_flops

LOCAL_SEQUENCES = 16
REFERENCE_SEQUENCES = 32
NODE_SPEEDS = (0.55, 0.65, 0.80, 1.00, 1.15, 1.25, 1.45, 1.65)
NODE_UPLINK_MBPS = (10, 20, 30, 50, 75, 100, 150, 200)
ARMS = {
    "full": (0, "dense", False),
    "full_diloco": (0, "dense", False),
    "merge_dense": (8, "dense", True),
    "merge_rank64": (8, "rank64", True),
    "merge_frozen": (8, "frozen", True),
    "fixed_dense": (8, "dense", False),
}
DEFAULT_ARMS = tuple(ARMS)
ARMS.update({
    "merge_rank32": (8, "rank32", True),
    "merge_r4_dense": (4, "dense", True),
    "fixed_r4_dense": (4, "dense", False),
    "fixed_r4_dense_reset": (4, "dense", False),
    "fixed_r16_dense": (16, "dense", False),
    "fixed_r32_dense": (32, "dense", False),
    "batch_r4_dense": (4, "dense", False),
    "batch_dense": (0, "dense", False),
    "batch_rank64": (8, "rank64", True),
    "batch_r8_dense": (8, "dense", False),
    "batch_r16_dense": (16, "dense", False),
    "batch_r32_dense": (32, "dense", False),
    "batch_ab_r4_dense": (4, "dense", False),
    "batch_ab_r32_dense": (32, "dense", False),
    "batch_merge_r4_dense": (4, "dense", True),
    "batch_merge_r32_dense": (32, "dense", True),
    "batch_r32_embed64": (32, "rank64", False),
    "batch_r32_embed32": (32, "rank32", False),
})
LARGE_BATCH_ARMS = {arm for arm in ARMS if arm.startswith("batch_")}
TRAINABLE_A_ARMS = {"batch_ab_r4_dense", "batch_ab_r32_dense"}
QUANTIZED_FORMATS = {"int8": torch.int8, "e5m2": torch.float8_e5m2, "e4m3": torch.float8_e4m3fn}


class ResidualEmbedding(Weight):
    def __init__(self, base, rank, seed):
        nn.Module.__init__(self)
        self.w = base.w.requires_grad_(False)
        generator = torch.Generator(device="cuda").manual_seed(seed)
        directions = torch.randn(self.w.shape[1], 64, generator=generator, device="cuda")[:, :rank]
        self.register_buffer("right", torch.linalg.qr(directions).Q.T.contiguous())
        self.left = nn.Parameter(self.w.new_zeros(self.w.shape[0], rank))

    def forward(self):
        return self.w + self.left @ self.right


@torch.no_grad()
def evaluate(model, validation, probe=False):
    if probe:
        return model(validation[:16]).item()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return torch.stack([model(batch) for batch in validation.split(64)]).mean().item()


def optimizer(parameters):
    return torch.optim.AdamW(parameters, betas=(0.9, 0.95), weight_decay=0.01, fused=True)


def learning_rate(step, steps, peak_lr, warmup_steps=32):
    warmup = min((step + 1) / warmup_steps, 1)
    decay = 0.55 + 0.45 * math.cos(math.pi * step / steps)
    return peak_lr * warmup * decay


def train_step(model, parameters, opt, batch, step, steps, peak_lr, warmup_steps=32):
    if isinstance(opt, InnerOptimizer):
        opt.set_lr_multiplier(learning_rate(step, steps, 1.0, warmup_steps))
    else:
        opt.param_groups[0]["lr"] = learning_rate(step, steps, peak_lr, warmup_steps)
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(batch)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(parameters, 1.0)
    opt.step()


@torch.no_grad()
def reset_backbone(model, state_optimizer, basis_seed=None):
    if basis_seed is not None:
        generator = torch.Generator(device="cuda").manual_seed(basis_seed)
    for layer in model.modules():
        if isinstance(layer, Linear):
            if basis_seed is not None:
                layer.w.add_(layer.b @ layer.a)
                layer.a.normal_(std=1 / math.sqrt(layer.a.shape[1]), generator=generator)
                layer.b.zero_()
            state_optimizer.state[layer.b].clear()


@torch.no_grad()
def transmit(delta, codec):
    if codec == "fp32":
        return delta, delta.numel() * delta.element_size()
    dtype = QUANTIZED_FORMATS[codec]
    max_level = 127 if codec == "int8" else torch.finfo(dtype).max
    blocks = F.pad(delta, (0, -delta.numel() % 256)).view(-1, 256)
    scales = (blocks.abs().amax(dim=1) / max_level).to(torch.bfloat16)
    safe = torch.where(scales > 0, scales, 1).float()
    normalized = blocks / safe[:, None]
    if codec == "int8":
        normalized = normalized.round()
    levels = normalized.clamp(-max_level, max_level).to(dtype)
    scale_bytes = scales.view(torch.int16).cpu().numpy().astype("<i2", copy=False).tobytes()
    level_bytes = levels.view(torch.uint8).cpu().numpy().tobytes()
    payload = subprocess.run(
        ["zstd", "-q", "-3", "-c"], input=scale_bytes + level_bytes, capture_output=True, check=True
    ).stdout
    decoded = (levels.float() * scales.float()[:, None]).flatten()[:delta.numel()]
    return decoded, len(payload)


def log(**fields):
    sys.stdout.write(json.dumps(fields, allow_nan=False) + "\n")
    sys.stdout.flush()


def worker_schedule(allocation):
    schedules = [[] for _ in allocation]
    slot = 0
    for step in range(max(allocation)):
        stage_start = slot
        for worker, count in enumerate(allocation):
            if step < count:
                schedules[worker].append((slot, stage_start))
                slot += 1
    return schedules


def large_batch_step(model, parameters, opt, group, schedules, codec, chunk_sequences=0):
    microbatches = group.flatten(0, 1)
    sequences_per_slot = microbatches.shape[1]
    total_sequences = len(microbatches) * sequences_per_slot
    aggregate = parameters[0].new_zeros(sum(parameter.numel() for parameter in parameters))
    uploaded = 0
    for schedule in schedules:
        opt.zero_grad(set_to_none=True)
        worker_sequences = len(schedule) * sequences_per_slot
        if chunk_sequences:
            worker_batch = microbatches[[slot for slot, _ in schedule]].flatten(0, 1)
            chunks = worker_batch.split(chunk_sequences)
        else:
            chunks = (microbatches[slot] for slot, _ in schedule)
        for batch in chunks:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(batch) * (len(batch) / worker_sequences)
            loss.backward()
        gradients = parameters_to_vector([parameter.grad for parameter in parameters])
        decoded, size = transmit(gradients, codec)
        aggregate.add_(decoded, alpha=worker_sequences / total_sequences)
        uploaded += size
    offset = 0
    for parameter in parameters:
        parameter.grad = aggregate[offset:offset + parameter.numel()].view_as(parameter)
        offset += parameter.numel()
    torch.nn.utils.clip_grad_norm_(parameters, 1.0)
    opt.step()
    return uploaded


def round_work(stream, allocations, sequences_per_step):
    offset = 0
    schedules = {}
    for allocation in allocations:
        if allocation not in schedules:
            schedules[allocation] = worker_schedule(allocation)
        end = offset + sum(allocation) * sequences_per_step
        group = stream[offset:end].reshape(-1, 1, sequences_per_step, T + 1)
        yield group, allocation, schedules[allocation], end * T
        offset = end


def run(args, arm, seed, workers, horizon, validation):
    rank, embedding, merge = ARMS[arm]
    large_batch = arm in LARGE_BATCH_ARMS
    reset = merge or arm == "fixed_r4_dense_reset"
    torch.manual_seed(seed)
    base = GPT().cuda()
    if rank:
        model = setup(base, f"r{rank}", 0, seed * 1000, args.backbone_basis_rank,
                      train_a=arm in TRAINABLE_A_ARMS)[0]
    else:
        model = base
    if embedding.startswith("rank"):
        embedding_rank = int(embedding[4:])
        model.token = ResidualEmbedding(model.token, embedding_rank, seed * 1000 + 1)
    elif embedding == "frozen":
        model.token.w.requires_grad_(False)
    initial = evaluate(model, validation)
    original = evaluate(base, validation)
    if abs(initial - original) > 1e-5:
        raise RuntimeError(f"Different initial loss: {initial} vs {original}")
    del base
    parameters = trainable(model)
    total_trainable = sum(p.numel() for p in parameters)
    inner_name = args.inner_optimizer
    if inner_name:
        hidden_matrices = [module.w for module in model.modules() if isinstance(module, Linear)]
        matrix_flops = optimizer_matrix_flops(inner_name, hidden_matrices)
    ref_tokens = REFERENCE_SEQUENCES * T
    logical_workers = workers if arm != "full" else 1
    worker_batch_tokens = args.worker_batch_tokens if arm != "full" else ref_tokens
    step_tokens = worker_batch_tokens * logical_workers
    round_tokens = step_tokens * horizon
    allocation = tuple(args.worker_steps or [horizon] * logical_workers)
    eval_tokens = args.eval_tokens or round_tokens
    variable_work = args.round_worker_steps is not None
    if variable_work:
        pattern = [tuple(row) for row in args.round_worker_steps]
        allocations = [pattern[index % len(pattern)] for index in range(args.rounds)]
        budget = sum(map(sum, allocations)) * worker_batch_tokens
    else:
        budget = args.tokens
        intervals = [("token budget", budget), ("evaluation", eval_tokens)]
        if reset:
            intervals.append(("merge", args.merge_tokens))
        for name, tokens in intervals:
            if tokens % round_tokens:
                raise ValueError(f"{name} must be a multiple of {round_tokens} tokens")
        allocations = [allocation] * (budget // round_tokens)
    lr_round_tokens = args.round_lr_reference_tokens or round_tokens
    schedule_steps = len(allocations) * lr_round_tokens / ref_tokens if variable_work else budget // ref_tokens
    warmup_steps = 32 if args.warmup_rounds is None else args.warmup_rounds * lr_round_tokens / ref_tokens
    stream = data("train", budget // T)
    if arm == "full" or large_batch:
        opt = optimizer(parameters)
    else:
        outer = torch.optim.SGD(parameters, lr=0.5, momentum=0.7, nesterov=True, foreach=True)
    train_seconds = max_worker_seconds = update_seconds = 0.0
    modeled_profile_seconds = 0.0
    upload_bytes = 0
    peak_merge_gap = 0.0
    meta = dict(arm=arm, seed=seed, workers=logical_workers, horizon=horizon, codec=args.codec,
                trainable=total_trainable, initial=initial,
                peak_lr=PEAK_LR[inner_name] if inner_name else args.lr, budget=budget,
                merge_tokens=args.merge_tokens if merge else None, concurrent_jobs=args.jobs)
    meta.update(worker_batch_tokens=worker_batch_tokens, warmup_rounds=args.warmup_rounds,
                backbone_basis_rank=args.backbone_basis_rank,
                sync_chunk_sequences=args.sync_chunk_sequences if large_batch else None)
    if reset and not merge:
        meta["momentum_reset_tokens"] = args.merge_tokens
    if args.node_profile:
        meta["worker_steps"] = allocation
    if variable_work:
        meta["round_lr_schedule"] = True
    if args.round_lr_reference_tokens is not None:
        meta["round_lr_reference_tokens"] = lr_round_tokens
    compute_fields = {}
    if inner_name:
        meta["inner_optimizer"] = inner_name
        compute_fields = dict(local_steps=0, nominal_model_flops=0, optimizer_matrix_flops=0)
    log(**meta, round=0, tokens=0, val=initial, upload_bytes=0, train_seconds=0,
        max_worker_seconds=0, update_seconds=0, peak_merge_gap=0,
        modeled_profile_seconds=0 if args.node_profile else None, **compute_fields)
    for index, (group, allocation, schedules, tokens) in enumerate(
        round_work(stream, allocations, worker_batch_tokens // T)
    ):
        round_start = time.perf_counter()
        if arm == "full":
            train_step(model, parameters, opt, group[0, 0], index, schedule_steps, args.lr, warmup_steps)
        elif large_batch:
            midpoint = (index + 0.5) * round_tokens / ref_tokens - 0.5
            opt.param_groups[0]["lr"] = learning_rate(midpoint, schedule_steps, args.lr, warmup_steps)
            upload_bytes += large_batch_step(model, parameters, opt, group, schedules, args.codec,
                                             args.sync_chunk_sequences)
        else:
            parent = parameters_to_vector(parameters).detach()
            aggregate = torch.zeros_like(parent)
            worker_times = []
            modeled_times = []
            batches = group.flatten(0, 1)
            for worker, schedule in enumerate(schedules):
                # Clone so local optimizer updates never mutate the canonical round parent.
                vector_to_parameters(parent.clone(), parameters)
                opt = (build_inner(inner_name, parameters, hidden_matrices)
                       if inner_name else optimizer(parameters))
                torch.cuda.synchronize()
                start = time.perf_counter()
                for slot, stage_start in schedule:
                    if variable_work:
                        position = (index + 0.5) * lr_round_tokens / ref_tokens - 0.5
                    else:
                        position = (index * round_tokens + stage_start * worker_batch_tokens) / ref_tokens
                    train_step(model, parameters, opt, batches[slot], position,
                               schedule_steps, args.lr, warmup_steps)
                delta = parameters_to_vector(parameters).detach() - parent
                decoded, size = transmit(delta, args.codec)
                aggregate.add_(decoded, alpha=len(schedule) / sum(allocation))
                upload_bytes += size
                if args.node_profile:
                    compute = len(schedule) * worker_batch_tokens / (40_000 * NODE_SPEEDS[worker])
                    uplink = size * 8 / (NODE_UPLINK_MBPS[worker] * 1_000_000)
                    modeled_times.append(compute + uplink)
                torch.cuda.synchronize()
                worker_times.append(time.perf_counter() - start)
            max_worker_seconds += max(worker_times)
            if modeled_times:
                modeled_profile_seconds += max(modeled_times)
            start = time.perf_counter()
            vector_to_parameters(parent, parameters)
            offset = 0
            for parameter in parameters:
                parameter.grad = -aggregate[offset:offset + parameter.numel()].view_as(parameter)
                offset += parameter.numel()
            outer.step()
            torch.cuda.synchronize()
            update_seconds += time.perf_counter() - start
        torch.cuda.synchronize()
        train_seconds += time.perf_counter() - round_start
        if reset and tokens % args.merge_tokens == 0 and tokens < budget:
            if merge:
                before = evaluate(model, validation, probe=True)
            start = time.perf_counter()
            basis_seed = seed * 1000 + 100 + tokens // args.merge_tokens if merge else None
            reset_backbone(model, opt if large_batch else outer, basis_seed)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            train_seconds += elapsed
            update_seconds += elapsed
            if merge:
                after = evaluate(model, validation, probe=True)
                gap = abs(after - before)
                if gap > 2e-5:
                    raise RuntimeError(f"Merge changed the effective model loss by {gap}")
                peak_merge_gap = max(peak_merge_gap, gap)
        if variable_work or tokens % eval_tokens == 0 or tokens == budget:
            loss = evaluate(model, validation)
            if inner_name:
                local_steps = tokens // worker_batch_tokens
                compute_fields = dict(
                    local_steps=local_steps,
                    nominal_model_flops=6 * total_trainable * tokens,
                    optimizer_matrix_flops=matrix_flops * local_steps,
                )
            round_fields = {"round_worker_steps": allocation} if variable_work else {}
            log(**meta, round=index + 1, tokens=tokens, val=loss, upload_bytes=upload_bytes,
                train_seconds=train_seconds, max_worker_seconds=max_worker_seconds,
                update_seconds=update_seconds, peak_merge_gap=peak_merge_gap,
                modeled_profile_seconds=modeled_profile_seconds if args.node_profile else None,
                **round_fields, **compute_fields)


def run_job(args, arm, seed, workers, horizon):
    # pilot12.data reads the local packed binary files.
    os.chdir(args.data_dir)
    run(args, arm, seed, workers, horizon, data("val", 512))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="contains train.bin and val.bin")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=DEFAULT_ARMS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 42])
    parser.add_argument("--workers", nargs="+", type=int, default=[2])
    parser.add_argument("--horizon", type=int, default=64)
    parser.add_argument("--worker-batch-tokens", type=int, default=LOCAL_SEQUENCES * T)
    parser.add_argument("--warmup-rounds", type=int, help="override the default token-based warmup")
    parser.add_argument("--backbone-basis-rank", type=int,
                        help="sample a common larger basis, then take its first rank rows")
    parser.add_argument("--sync-chunk-sequences", type=int, default=0,
                        help="combine synchronous forward passes up to this many sequences at a time")
    parser.add_argument("--tokens", type=int, default=4_194_304, help="token budget for fixed allocations")
    parser.add_argument("--eval-tokens", type=int, default=262_144,
                        help="0 and explicit round allocations evaluate every round")
    parser.add_argument("--merge-tokens", type=int, default=1_048_576)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--inner-optimizer", choices=PEAK_LR,
                        help="use a fixed optimizer-specific LR for the full-dense DiLoCo sweep")
    parser.add_argument("--codec", choices=(*QUANTIZED_FORMATS, "fp32"), default="int8")
    parser.add_argument("--node-profile", action="store_true", help="model compute and uplinks for 8 workers")
    parser.add_argument("--worker-steps", nargs="+", type=int, help="override each worker's local step count")
    parser.add_argument("--round-worker-steps", action="append", nargs="+", type=int,
                        help="steps per active DiLoCo worker (up to --workers), repeat to cycle rounds")
    parser.add_argument("--rounds", type=int, help="round budget when using --round-worker-steps")
    parser.add_argument("--round-lr-reference-tokens", type=int,
                        help="share one round-indexed LR schedule across explicit worker plans")
    parser.add_argument("--jobs", type=int, help="parallel runs on one GPU (default: 3 for sweeps and 256-step runs)")
    args = parser.parse_args()
    if args.inner_optimizer and (args.arms != ["full_diloco"] or args.lr != 0.001):
        parser.error("--inner-optimizer requires --arms full_diloco and sets its own peak LR")
    args.data_dir = args.data_dir.resolve()
    if args.jobs is None:
        args.jobs = 3 if len(args.workers) > 1 or args.horizon >= 256 else 1
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.worker_batch_tokens < T or args.worker_batch_tokens % T:
        parser.error(f"--worker-batch-tokens must be a positive multiple of {T}")
    if args.warmup_rounds is not None and args.warmup_rounds < 1:
        parser.error("--warmup-rounds must be positive")
    if args.sync_chunk_sequences < 0:
        parser.error("--sync-chunk-sequences must be nonnegative")
    largest_rank = max(ARMS[arm][0] for arm in args.arms)
    if args.backbone_basis_rank is not None and args.backbone_basis_rank < max(1, largest_rank):
        parser.error("--backbone-basis-rank must cover all selected backbone ranks")
    if args.node_profile and (args.workers != [8] or (LARGE_BATCH_ARMS | {"full"}).intersection(args.arms)):
        parser.error("--node-profile requires exactly 8 DiLoCo workers")
    if args.worker_steps:
        if not args.node_profile or len(args.worker_steps) != 8 or min(args.worker_steps) < 1:
            parser.error("--worker-steps requires --node-profile and 8 positive step counts")
        if sum(args.worker_steps) != 8 * args.horizon:
            parser.error("--worker-steps must preserve the equal-allocation round token budget")
    if args.round_worker_steps:
        if not args.rounds or args.rounds < 1:
            parser.error("--round-worker-steps requires a positive --rounds")
        if args.node_profile or any(arm in LARGE_BATCH_ARMS or arm in ("full", "fixed_r4_dense_reset")
                                   or ARMS[arm][2] for arm in args.arms):
            parser.error("--round-worker-steps requires DiLoCo without merges or a node timing profile")
        if len(args.workers) != 1 or any(len(row) > args.workers[0] or min(row) < 1
                                          for row in args.round_worker_steps):
            parser.error("--round-worker-steps needs up to --workers positive counts in every round")
    elif args.rounds is not None:
        parser.error("--rounds requires --round-worker-steps")
    if args.round_lr_reference_tokens is not None:
        if not args.round_worker_steps or args.round_lr_reference_tokens < 1:
            parser.error("--round-lr-reference-tokens requires --round-worker-steps and a positive value")
    jobs = []
    for seed in args.seeds:
        for arm in args.arms:
            if arm == "full":
                jobs.append((arm, seed, 1, 1))
            else:
                for workers in args.workers:
                    jobs.append((arm, seed, workers, args.horizon))
    if args.jobs == 1:
        for job in jobs:
            run_job(args, *job)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
            results = [pool.submit(run_job, args, *job) for job in jobs]
            for result in results:
                result.result()


if __name__ == "__main__":
    main()
