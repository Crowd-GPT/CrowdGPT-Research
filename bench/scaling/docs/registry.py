import csv, json

with open("experiment_matrix.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(
        "run_id phase batch_tokens peak_lr seed target_tokens horizon_tokens".split()
    )
    for b in [8192, 32768, 131072, 524288]:
        for i, lr in enumerate([0.0001, 0.0003, 0.0009]):
            w.writerow([f"E01-{b}-screen-{i}", "screen", b, lr, 0, 2**28, 2**30])
        for rank in [1, 2]:
            for seed in [1, 2, 3]:
                w.writerow(
                    [
                        f"E01-{b}-rank{rank}-{seed}",
                        "confirm",
                        b,
                        f"screen_rank_{rank}",
                        seed,
                        2**30,
                        2**30,
                    ]
                )
json.dump(
    dict.fromkeys(
        "run_id git_revision environment model tokenizer_hash train_manifest validation_manifest seed data_seed global_tokens microbatch world_size rate_trace target_tokens schedule_horizon peak_lr optimizer density refresh_interval verifier_policy loss_target".split()
    ),
    open("run_template.json", "w"),
    indent=2,
)
