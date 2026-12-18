"""Measure hf-xet deduplication on sequential MuLoCo artifacts in a local CAS."""

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import hf_xet
import numpy as np
from safetensors.torch import save_file
import torch

from crowdgpt_worker.contracts import Artifact, Task
from crowdgpt_worker.nvfp4 import unpack_update
from crowdgpt_worker.training import CudaTrainingEngine, parameter_layout
from pilot12 import GPT, T


def compressed_frames(source, target, chunk_size):
    """Store one independent zstd level-1 frame per fixed-size input chunk."""
    with source.open("rb") as head, target.open("wb") as output:
        while chunk := head.read(chunk_size):
            subprocess.run(["zstd", "-q", "-1", "-c"], input=chunk, stdout=output, check=True)


def sample_artifacts(args, root):
    torch.manual_seed(args.seed)
    model = GPT().cuda()
    parameters = list(model.parameters())
    shapes = [p.shape for p in parameters]
    optimizer = torch.optim.SGD(parameters, lr=0.5, momentum=0.7, nesterov=True, foreach=True)
    engine = CudaTrainingEngine(0)

    valid_tokens = args.steps * args.microbatch * T
    tokens = root / "tokens.bin"
    source = np.fromfile(args.tokens, dtype="<u2", count=args.rounds * valid_tokens + 1)
    if source.size != args.rounds * valid_tokens + 1:
        raise ValueError("token file is too small for the requested rounds")
    source.astype("<i4").tofile(tokens)
    task = Task(
        run_id="xet-local", task_id="trial", attempt_id="producer", role="producer", parent_commit="parent",
        parent=Artifact("", 0), tokens=Artifact("", tokens.stat().st_size), layout_sha256=parameter_layout(model),
        width=384, layers=7, heads=6, vocab_size=4096, sequence_length=T, token_offset=0,
        seed=args.seed, precision="bf16", steps=args.steps, microbatch_size=args.microbatch,
        accumulation=1, muon_lr=0.02, adamw_lr=0.001, schedule_step=0, schedule_steps=args.steps,
        warmup_steps=1,
    )
    checkpoints, updates = [], []
    for index in range(args.rounds + 1):
        checkpoint = root / f"checkpoint-{index}.safetensors"
        save_file({key: value.cpu() for key, value in model.state_dict().items()}, checkpoint)
        checkpoints.append(checkpoint)
        if index == args.rounds:
            break
        task = replace(task, task_id=f"task-{index}", parent_commit=f"parent-{index}",
                       token_offset=index * valid_tokens)
        packet = engine.train(task, checkpoint, tokens, lambda step: None)
        update = root / f"delta-{index}.bin"
        update.write_bytes(packet)
        updates.append(update)
        offset = 0
        decoded = unpack_update(packet, shapes, task.precision, device="cuda")
        for parameter in parameters:
            count = parameter.numel()
            parameter.grad = -decoded[offset:offset + count].view_as(parameter)
            offset += count
        optimizer.step()
    return checkpoints, updates


def chunk_schemes(path):
    """Count chunk headers before the local CAS xorb footer."""
    names = {0: "none", 1: "lz4", 2: "bg4-lz4"}
    counts = Counter()
    with path.open("rb") as file:
        while (header := file.read(8)) and header[0] == 0:
            if len(header) != 8 or header[4] not in names:
                raise ValueError(f"invalid xorb chunk header in {path.name}")
            compressed = int.from_bytes(header[1:4], "little")
            raw = int.from_bytes(header[5:8], "little")
            if not 0 < compressed <= raw <= 128 * 1024:
                raise ValueError(f"invalid xorb chunk length in {path.name}")
            counts[names[header[4]]] += 1
            file.seek(compressed, os.SEEK_CUR)
    return counts


def measure(root, label, files, original_sizes, compression_seconds, seed, policy):
    config = hf_xet.XetConfig().with_config("xorb.compression_policy", policy)
    session = hf_xet.XetSession(config=config)
    cas = root / f"cas-{label}-{policy}"
    endpoint = f"local://{cas.as_posix()}"
    seen = set()
    for index, source in enumerate([*files, files[-1]]):
        started = time.perf_counter()
        commit = session.new_upload_commit(endpoint=endpoint)
        commit.start_upload_file(str(source))
        report = commit.wait_to_finish()
        seconds = time.perf_counter() - started
        metrics = report.dedup_metrics
        fields = {name: getattr(metrics, name) for name in (
            "total_bytes", "deduped_bytes", "deduped_chunks", "new_bytes", "total_chunks", "new_chunks",
            "xorb_bytes_uploaded", "shard_bytes_uploaded", "total_bytes_uploaded",
        )}
        xorbs = {path for path in (cas / "xet/xorbs/xorbs").glob("default.*") if len(path.suffix) == 65}
        schemes = Counter()
        for path in xorbs - seen:
            schemes.update(chunk_schemes(path))
        seen = xorbs
        if sum(schemes.values()) != metrics.new_chunks or (policy != "auto" and schemes.keys() - {"none", policy}):
            raise ValueError(f"unexpected xorb schemes for {policy}: {schemes}")
        row = dict(series=label, policy=policy, schemes=schemes, seed=seed, index=index,
                   replay=index == len(files), local_seconds=seconds,
                   original_bytes=original_sizes[min(index, len(files) - 1)],
                   compression_seconds=compression_seconds[index] if index < len(files) else 0,
                   **fields)
        if row["replay"]:
            restored = root / f"{label}.restored"
            info = next(iter(report.uploads.values())).xet_info
            started = time.perf_counter()
            download = session.new_file_download_group(endpoint=endpoint)
            download.start_download_file(info, str(restored))
            download.wait_to_finish()
            row["local_download_seconds"] = time.perf_counter() - started
            with source.open("rb") as original, restored.open("rb") as rebuilt:
                assert hashlib.file_digest(original, "sha256").digest() == hashlib.file_digest(rebuilt, "sha256").digest()
            row["roundtrip_sha256_matches"] = True
        print(json.dumps(row, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=Path, required=True, help="FineWeb-Edu pilot uint16 token file")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--chunk-kib", type=int, default=1024)
    parser.add_argument("--xet-policies", nargs="+", choices=("auto", "lz4", "bg4-lz4"), default=["auto"])
    args = parser.parse_args()
    if min(args.rounds, args.steps, args.microbatch, args.chunk_kib) < 1:
        parser.error("rounds, steps, microbatch, and chunk-kib must be positive")
    if not shutil.which("zstd"):
        parser.error("zstd is required for the independently compressed chunk comparison")
    os.environ["HF_XET_TELEMETRY_ENABLED"] = "0"
    print(json.dumps(dict(kind="config", hf_xet=version("hf-xet"), torch=str(torch.__version__),
                          gpu=torch.cuda.get_device_name(), rounds=args.rounds, steps=args.steps,
                          microbatch=args.microbatch, seed=args.seed, chunk_kib=args.chunk_kib,
                          xet_policies=args.xet_policies)), flush=True)
    with tempfile.TemporaryDirectory(prefix="crowdgpt-xet-") as directory:
        root = Path(directory)
        checkpoints, updates = sample_artifacts(args, root)
        for label, files in (("checkpoint", checkpoints), ("packed_delta", updates)):
            sizes = [file.stat().st_size for file in files]
            compressed = []
            timings = []
            for source in files:
                target = source.with_suffix(".frames.zst")
                started = time.perf_counter()
                compressed_frames(source, target, args.chunk_kib * 1024)
                timings.append(time.perf_counter() - started)
                compressed.append(target)
            for policy in dict.fromkeys(args.xet_policies):
                measure(root, label, files, sizes, [0.0] * len(files), args.seed, policy)
                measure(root, f"{label}_zstd_chunks", compressed, sizes, timings, args.seed, policy)


if __name__ == "__main__":
    main()
