"""Reproduce the fixed-round DiLoCo token-allocation comparison."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random
import subprocess
import sys

from pretrain12_independent import RUNNER, SEEDS


ROUNDS = 64
PATTERNS = {
    "fixed-minimum": ((4, 4, 4, 4),),
    "fixed-matched-equal": ((6, 6, 6, 6),),
    "fixed-matched-unequal": ((4, 5, 7, 8),),
    "variable-equal": ((4, 4, 4, 4), (5, 5, 5, 5), (7, 7, 7, 7), (8, 8, 8, 8)),
    "variable-unequal": ((4, 4, 4, 4), (4, 4, 5, 7), (4, 6, 8, 10), (4, 6, 11, 11)),
}


def allocations(pattern, seed):
    rng = random.Random(seed)
    for _ in range(ROUNDS // len(pattern)):
        block = list(pattern)
        rng.shuffle(block)
        yield from block


def run(data_dir, output_dir, name, seed):
    command = [
        sys.executable, str(RUNNER), "--data-dir", str(data_dir), "--arms", "full_diloco",
        "--seeds", str(seed), "--workers", "4", "--horizon", "4", "--rounds", str(ROUNDS),
        "--worker-batch-tokens", "2048", "--lr", "0.001", "--warmup-rounds", "4",
        "--codec", "fp32", "--jobs", "1",
    ]
    for worker_steps in allocations(PATTERNS[name], seed):
        command.extend(["--round-worker-steps", *map(str, worker_steps)])
    label = f"{name}-s{seed}"
    with (output_dir / f"{label}.jsonl").open("w") as log:
        subprocess.run(command, stdout=log, check=True)
    print(f"Completed {label}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--parallel", type=int, default=4)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(args.data_dir, args.output_dir, name, seed) for name in PATTERNS for seed in SEEDS]
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        list(pool.map(lambda task: run(*task), tasks))


if __name__ == "__main__":
    main()
