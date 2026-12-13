"""Expected costs for independent after-commit audits. No consensus or security guarantee."""

import csv, math

with open("audit.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(
        "P_B N audit_pct expected_checks_per_step extra_FLOPs_for_100P verifier_count_200T_average_compute_only full_previous_residual_GB_per_step sampled_MB_per_step selection_pct_10 selection_pct_100 selection_pct_500".split()
    )
    for p in (1, 3, 7, 32):
        # group = 2048 FP32 values, two independent binary paths, 32B per hash
        levels = math.ceil(math.log2(p * 1e9 / 2048))
        for n in [64, 256, 1024, 4096, 16384]:
            for q in [0.001, 0.005, 0.01, 0.02, 0.05]:
                checks = q * n
                w.writerow(
                    [
                        p,
                        n,
                        100 * q,
                        checks,
                        q * 600 * (p * 1e9) ** 2,
                        math.ceil(checks * 56.5 / 200),
                        checks * p * 4,
                        checks * 256 * 2 * (8192 + 32 * levels) / 1e6,
                        *[round(100 * (1 - (1 - q) ** i), 4) for i in (10, 100, 500)],
                    ]
                )
with open("coverage.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(
        "bad_group_pct sampled_groups conditional_hit_pct audit_pct hit_pct_100_attacks hit_pct_500_attacks".split()
    )
    for fraction in [1 / 15625000, 0.0001, 0.001, 0.01, 0.1, 1]:
        for groups in [64, 256, 1024]:
            hit = 1 - (1 - fraction) ** groups
            w.writerow(
                [
                    fraction * 100,
                    groups,
                    100 * hit,
                    1,
                    *[100 * (1 - (1 - 0.01 * hit) ** i) for i in (100, 500)],
                ]
            )
