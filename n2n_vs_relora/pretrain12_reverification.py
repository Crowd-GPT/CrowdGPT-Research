"""Measure precision and NVFP4 drift in gradients and MuLoCo task deltas."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch
from torch.nn.utils import parameters_to_vector

from pilot12 import GPT, Linear, T
from pretrain12_inner_optim import build_inner
from pretrain12_muloco import pack_delta, token_windows, unpack_delta


MODELS = {"small": (128, 4, 2), "base": (384, 7, 6), "wide": (768, 8, 12)}


def trajectory(shape, seed, batches, horizons, bf16):
    torch.manual_seed(seed)
    model = GPT(*shape).cuda()
    parameters = list(model.parameters())
    hidden = [module.w for module in model.modules() if isinstance(module, Linear)]
    optimizer = build_inner("muon", parameters, hidden)
    parent = parameters_to_vector(parameters).detach()
    result = {}
    for step, batch in enumerate(batches, 1):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            loss = model(batch)
        loss.backward()
        if step == 1:
            result["gradient"] = parameters_to_vector([p.grad for p in parameters])
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        if step in horizons:
            result[f"delta_{step}"] = parameters_to_vector(parameters).detach() - parent
    return result


def decoded(vector):
    return unpack_delta(pack_delta(vector), vector.numel(), vector.device)


def metrics(reference, candidate):
    reference_norm = torch.linalg.vector_norm(reference)
    candidate_norm = torch.linalg.vector_norm(candidate)
    if not torch.isfinite(reference_norm) or not torch.isfinite(candidate_norm):
        raise ValueError("Non-finite gradient or delta norm")
    if min(reference_norm.item(), candidate_norm.item()) <= 0:
        raise ValueError("Cosine distance requires nonzero vectors")
    # Half the squared distance of unit vectors avoids subtracting nearly equal
    # floating-point values when the cosine is close to one.
    distance = (reference / reference_norm - candidate / candidate_norm).square().sum() / 2
    relative_l2 = torch.linalg.vector_norm(reference - candidate) / reference_norm
    return dict(cosine=1 - distance.item(), cosine_distance=distance.item(),
                relative_l2=relative_l2.item())


def compare(fp32, bf16, other):
    packed_fp32 = decoded(fp32)
    packed_bf16 = decoded(bf16)
    packed_other = decoded(other)
    cases = (
        ("raw_fp32_vs_bf16", fp32, bf16, other),
        ("raw_fp32_vs_nvfp4_bf16", fp32, packed_bf16, packed_other),
        ("nvfp4_fp32_vs_nvfp4_bf16", packed_fp32, packed_bf16, packed_other),
        ("raw_bf16_vs_nvfp4_bf16", bf16, packed_bf16, packed_other),
    )
    for name, reference, same, mismatch in cases:
        yield name, metrics(reference, same), metrics(reference, mismatch)


def report_thresholds(groups, multiplier, holdout):
    for (vector, comparison), rows in groups.items():
        calibration = [row for row in rows if row["seed"] != holdout]
        held_out = [row for row in rows if row["seed"] == holdout]
        errors = ("cosine_distance", "relative_l2")
        limit = {key: multiplier * max(row["matched"][key] for row in calibration)
                 for key in errors}

        def passes(measurement):
            return all(measurement[key] <= limit[key] for key in errors)

        print(json.dumps({
            "type": "threshold", "vector": vector, "comparison": comparison,
            "holdout_seed": holdout, "multiplier": multiplier, "limit": limit,
            "min_cosine": 1 - limit["cosine_distance"],
            "holdout_matches_passed": sum(passes(row["matched"]) for row in held_out),
            "holdout_mismatches_passed": sum(passes(row["different_batch"]) for row in held_out),
            "holdout_cases": len(held_out),
        }, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--sizes", nargs="+", choices=MODELS, default=tuple(MODELS))
    parser.add_argument("--seeds", type=int, nargs="+", default=(17, 42, 73))
    parser.add_argument("--steps", nargs="+", type=int, default=(1, 4, 16))
    parser.add_argument("--batch-tokens", type=int, default=2048)
    parser.add_argument("--margin", type=float, default=2.0)
    args = parser.parse_args()
    if (len(set(args.seeds)) != len(args.seeds) or len(args.seeds) < 2
            or min(args.steps) < 1 or args.batch_tokens < T
            or args.batch_tokens % T or not 1 < args.margin < float("inf")):
        parser.error("Use distinct calibration and holdout seeds, positive steps, "
                     "batch tokens divisible by 128, and a finite margin above one")
    if not torch.cuda.is_available():
        parser.error("CUDA PyTorch is required")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    horizon = max(args.steps)
    batch_size = args.batch_tokens // T
    train = token_windows(args.data_dir / "train.bin", len(args.seeds) * 2 * horizon * batch_size)
    workloads = train.view(len(args.seeds), 2, horizon, batch_size, T + 1)
    groups = defaultdict(list)
    for size in args.sizes:
        for index, seed in enumerate(args.seeds):
            same, other = workloads[index]
            fp32 = trajectory(MODELS[size], seed, same, args.steps, bf16=False)
            bf16 = trajectory(MODELS[size], seed, same, args.steps, bf16=True)
            mismatch = trajectory(MODELS[size], seed, other, args.steps, bf16=True)
            for name, vector in fp32.items():
                for comparison, matched, different_batch in compare(vector, bf16[name], mismatch[name]):
                    row = dict(type="comparison", size=size, parameters=vector.numel(), seed=seed,
                               vector=name, comparison=comparison, matched=matched,
                               different_batch=different_batch)
                    print(json.dumps(row, allow_nan=False), flush=True)
                    groups[name, comparison].append(row)
            del fp32, bf16, mismatch, vector
    report_thresholds(groups, args.margin, holdout=args.seeds[-1])


if __name__ == "__main__":
    main()
