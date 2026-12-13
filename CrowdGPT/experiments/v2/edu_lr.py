"""Test sqrt(K) inner LR scaling at the largest worker count."""
from edu_compare import run

print("seed workers batch interval outer_lr momentum val_ce rounds serial_compute_s")
for seed in range(3):
    run(seed, 16, 8, 16, 1, 0, inner_lr=0.004)
