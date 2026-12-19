"""Compare DiLoCo local-step allocations at identical work per outer round."""

import argparse
from pathlib import Path
import subprocess
import sys

from pretrain12_independent import RUNNER, SEEDS


ROUNDS = 64
BATCH_TOKENS = 2_048
ROUND_TOKENS = 65_536
LARGE = (16, 16)
MEDIUM = (4,) * 8
SMALL = (1,) * 32
MIXED = (16,) + (1,) * 16
PATTERNS = {
    "large": (LARGE,),
    "medium": (MEDIUM,),
    "small": (SMALL,),
    # Rotate the long trajectory across first-step batch slots.
    "mixed": tuple(MIXED[offset:] + MIXED[:offset] for offset in range(len(MIXED))),
    "alternate-large-first": (LARGE, SMALL),
    "alternate-small-first": (SMALL, LARGE),
}


def run(data_dir, output_dir, name, seed):
    pattern = PATTERNS[name]
    if any(sum(steps) * BATCH_TOKENS != ROUND_TOKENS for steps in pattern):
        raise ValueError(f"{name} does not match the round token budget")
    workers = max(map(len, pattern))
    horizon = max(map(max, pattern))
    command = [
        sys.executable, str(RUNNER), "--data-dir", str(data_dir), "--arms", "full_diloco",
        "--seeds", str(seed), "--workers", str(workers), "--horizon", str(horizon),
        "--rounds", str(ROUNDS), "--round-lr-reference-tokens", str(ROUND_TOKENS),
        "--worker-batch-tokens", str(BATCH_TOKENS), "--lr", "0.001", "--warmup-rounds", "4",
        "--codec", "fp32", "--jobs", "1",
    ]
    for steps in pattern:
        command.extend(["--round-worker-steps", *map(str, steps)])
    label = f"{name}-s{seed}"
    print(f"Running {label}", flush=True)
    with (output_dir / f"{label}.jsonl").open("w") as output:
        subprocess.run(command, stdout=output, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=PATTERNS, default=list(PATTERNS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for name in args.arms:
            run(args.data_dir, args.output_dir, name, seed)


if __name__ == "__main__":
    main()
