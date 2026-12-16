"""Reproduce the independent 12M comparisons on one CUDA GPU."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys


PEAK_LRS = (0.001, 0.003, 0.006)
SEEDS = (17, 42)
WORKER_COUNTS = (1, 2, 4, 8, 16, 32)
SCALE_ARMS = ("batch_dense", "full_diloco")
CONTROL = "batch_r32_dense"
RUNNER = Path(__file__).with_name("pretrain12.py").resolve()


@dataclass(frozen=True)
class Trial:
    name: str
    arm: str
    seed: int
    workers: int
    horizon: int
    rounds: int
    lr: float
    worker_batch: int = 1024
    codec: str = "fp32"
    matched_basis: bool = False
    evaluate_every: int = 1

    @property
    def round_tokens(self):
        return self.workers * self.horizon * self.worker_batch

    def run(self, data_dir, output_dir):
        path = output_dir / f"{self.name}.jsonl"
        if path.exists():
            lines = path.read_text().splitlines()
            expected_evaluations = 1 + (self.rounds + self.evaluate_every - 1) // self.evaluate_every
            if len(lines) == expected_evaluations:
                try:
                    final = json.loads(lines[-1])
                except json.JSONDecodeError:
                    final = {}
                if final.get("round") == self.rounds:
                    expected = {
                        "arm": self.arm, "seed": self.seed, "workers": self.workers,
                        "horizon": self.horizon, "peak_lr": self.lr, "codec": self.codec,
                        "worker_batch_tokens": self.worker_batch, "tokens": self.round_tokens * self.rounds,
                        "warmup_rounds": 4, "backbone_basis_rank": 32 if self.matched_basis else None,
                    }
                    if any(final.get(key) != value for key, value in expected.items()):
                        raise RuntimeError(f"Settings mismatch in {path}")
                    return final

        command = [
            sys.executable, str(RUNNER), "--data-dir", str(data_dir), "--arms", self.arm,
            "--seeds", str(self.seed), "--workers", str(self.workers), "--horizon", str(self.horizon),
            "--worker-batch-tokens", str(self.worker_batch), "--tokens", str(self.round_tokens * self.rounds),
            "--lr", str(self.lr), "--codec", self.codec, "--warmup-rounds", "4", "--sync-chunk-sequences", "64",
            "--eval-tokens", str(self.evaluate_every * self.round_tokens), "--jobs", "1",
        ]
        if self.matched_basis:
            command.extend(("--backbone-basis-rank", "32"))
        with path.open("w") as log:
            subprocess.run(command, stdout=log, check=True)
        final = json.loads(path.read_text().splitlines()[-1])
        if final["round"] != self.rounds:
            raise RuntimeError(f"Incomplete run {path}")
        return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--parallel", type=int, default=4)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    calibration = [
        Trial(f"cal-scale-{arm}-{lr}", arm, 73, 4, 16, 32, lr)
        for arm in SCALE_ARMS for lr in PEAK_LRS
    ] + [
        Trial(f"cal-ablation-{CONTROL}-{lr}", CONTROL, 73, 4, 8, 128, lr)
        for lr in PEAK_LRS
    ]
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        rows = list(pool.map(lambda trial: trial.run(args.data_dir, args.output_dir), calibration))
        best_lr = {
            arm: min((row for row in rows if row["arm"] == arm), key=lambda row: row["val"])["peak_lr"]
            for arm in (*SCALE_ARMS, CONTROL)
        }
        print(f"Selected peak learning rates {best_lr}", flush=True)

        # Start the longest full-parameter runs early while the shorter trials complete.
        scale_order = (32, *WORKER_COUNTS[:-1])
        scaling = [
            Trial(f"scale-{arm}-{workers}-s{seed}", arm, seed, workers, 16, 32, best_lr[arm])
            for workers in scale_order for arm in reversed(SCALE_ARMS) for seed in SEEDS
        ]
        batch = [
            Trial(f"batch-1x{factor}-s{seed}", "batch_dense", seed, 1, 16, 32, best_lr["batch_dense"],
                  worker_batch=1024 * factor)
            for factor in WORKER_COUNTS[1:] for seed in SEEDS
        ]
        ablation_arms = (
            CONTROL, "batch_dense", "batch_r16_dense", "batch_r8_dense", "batch_r4_dense",
            "batch_merge_r32_dense", "batch_r32_embed64", "batch_r32_embed32",
        )
        ablations = [
            Trial(f"ablation-{arm}-s{seed}", arm, seed, 4, 8, 128, best_lr[CONTROL], matched_basis=True)
            for arm in ablation_arms for seed in SEEDS
        ] + [
            Trial(f"codec-{codec}-s{seed}", CONTROL, seed, 4, 8, 128, best_lr[CONTROL],
                  codec=codec, matched_basis=True)
            for codec in ("int8", "e4m3", "e5m2") for seed in SEEDS
        ]
        tasks = [*scaling[:2], *ablations, *scaling[2:], *batch]
        results = {pool.submit(trial.run, args.data_dir, args.output_dir): trial for trial in tasks}
        for result in as_completed(results):
            trial = results[result]
            row = result.result()
            print(f"{trial.name} CE {row['val']:.4f}", flush=True)


if __name__ == "__main__":
    main()
