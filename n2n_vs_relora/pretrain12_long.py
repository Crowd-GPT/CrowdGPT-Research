"""Run the long synchronous rank and full-dense method comparisons in order."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from pretrain12_independent import SEEDS, Trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--phase", choices=("both", "synchronous-rank", "full-dense", "dense-lr-check"),
                        default="both")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rank_trials = [
        Trial(f"rank-{arm}-s{seed}", arm, seed, 4, 8, 2048, 0.003, matched_basis=True, evaluate_every=4)
        for arm in ("batch_r4_dense", "batch_merge_r4_dense", "batch_dense") for seed in SEEDS
    ]
    dense_trials = [
        Trial(f"dense-{arm}-s{seed}", arm, seed, 4, 16, 512, 0.001, worker_batch=2048, evaluate_every=4)
        for arm in ("full_diloco", "batch_dense") for seed in SEEDS
    ]
    lower_lr_trials = [
        Trial(f"rank-lr-batch_dense-s{seed}", "batch_dense", seed, 4, 8, 2048, 0.001,
              matched_basis=True, evaluate_every=4)
        for seed in SEEDS
    ]
    phases = {
        "synchronous-rank": rank_trials,
        "full-dense": dense_trials,
        "dense-lr-check": lower_lr_trials,
    }
    selected = ("synchronous-rank", "full-dense") if args.phase == "both" else (args.phase,)
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        for phase in selected:
            print(f"Starting {phase}", flush=True)
            results = {pool.submit(trial.run, args.data_dir, args.output_dir): trial for trial in phases[phase]}
            for result in as_completed(results):
                trial = results[result]
                final = result.result()
                print(f"{trial.name} CE {final['val']:.4f}", flush=True)


if __name__ == "__main__":
    main()
