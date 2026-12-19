"""Run and summarize homogeneous DiLoCo inner-optimizer scaling."""

import argparse
import csv
from itertools import product
import json
import math
from pathlib import Path
import subprocess
import sys

from pretrain12_inner_optim import PEAK_LR


RUNNER = Path(__file__).with_name("pretrain12.py").resolve()
STEPS = (4, 8, 16)
WORKERS = (1, 2, 4)
SEED = 17
ROUNDS = 64
BATCH_TOKENS = 2048


def read_run(path, optimizer, steps, workers, rounds, seed):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != rounds + 1:
        raise ValueError(f"{path}: expected {rounds + 1} records, got {len(rows)}")
    for round_index, row in enumerate(rows):
        if (row["inner_optimizer"] != optimizer or row["seed"] != seed
                or row["round"] != round_index or row["workers"] != workers
                or row["horizon"] != steps or row["local_steps"] != round_index * workers * steps
                or row["tokens"] != round_index * workers * steps * BATCH_TOKENS
                or not math.isfinite(row["val"])):
            raise ValueError(f"{path}: invalid record at round {round_index}")
    return rows[-1]


def run_trial(data_dir, output_dir, optimizer, steps, workers, rounds, seed):
    trial = f"{optimizer}-h{steps}-w{workers}-s{seed}"
    path = output_dir / f"{trial}.jsonl"
    if not path.exists():
        pending = path.with_suffix(".partial")
        command = [
            sys.executable, str(RUNNER), "--data-dir", str(data_dir),
            "--arms", "full_diloco", "--inner-optimizer", optimizer, "--seeds", str(seed),
            "--workers", str(workers), "--horizon", str(steps),
            "--rounds", str(rounds), "--round-worker-steps", *([str(steps)] * workers),
            "--round-lr-reference-tokens", "65536", "--warmup-rounds", str(min(4, rounds)),
            "--worker-batch-tokens", str(BATCH_TOKENS), "--codec", "fp32", "--jobs", "1",
        ]
        print(f"Running {trial}", flush=True)
        with pending.open("w") as log:
            subprocess.run(command, stdout=log, check=True)
        read_run(pending, optimizer, steps, workers, rounds, seed)
        pending.rename(path)
    return read_run(path, optimizer, steps, workers, rounds, seed)


def summary_row(row, reference):
    drop = row["initial"] - row["val"]
    return {
        "optimizer": row["inner_optimizer"],
        "peak_lr": row["peak_lr"],
        "local_steps_per_worker": row["horizon"],
        "workers": row["workers"],
        "seed": row["seed"],
        "rounds": row["round"],
        "tokens": row["tokens"],
        "initial_ce": row["initial"],
        "final_ce": row["val"],
        "ce_drop": drop,
        "ce_drop_pct": 100 * drop / row["initial"],
        "ce_drop_vs_one_worker": drop / reference if reference not in (0, None) else "",
        "model_flops_6pd": row["nominal_model_flops"],
        "optimizer_matrix_flops": row["optimizer_matrix_flops"],
        "upload_bytes": row["upload_bytes"],
        "train_seconds": row["train_seconds"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--workers", type=int, nargs="+", default=WORKERS)
    parser.add_argument("--local-steps", type=int, nargs="+", choices=STEPS, default=(4,))
    parser.add_argument("--optimizers", nargs="+", choices=PEAK_LR, default=("muon", "soap_qr", "adamw"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    args = parser.parse_args()
    if args.rounds < 1 or min(args.workers) < 1:
        parser.error("--rounds and --workers must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    references = {}
    for workers, steps, name in product(sorted(set(args.workers)), args.local_steps, args.optimizers):
        row = run_trial(args.data_dir, args.output_dir, name, steps, workers, args.rounds, args.seed)
        if workers == 1:
            references[name, steps] = row["initial"] - row["val"]
        record = summary_row(row, references.get((name, steps)))
        records.append(record)
        pending = args.output_dir / "summary.partial"
        with pending.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=record)
            writer.writeheader()
            writer.writerows(records)
        pending.replace(args.output_dir / "summary.csv")
        print(f"  CE={row['val']:.4f}, drop={record['ce_drop_pct']:.2f}%, "
              f"train={row['train_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
