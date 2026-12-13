from edu_compare import run

print("seed workers batch interval outer_lr momentum val_ce rounds serial_compute_s")
for seed in range(3):
    for k in [1, 2, 4, 8, 16]:
        run(seed, k, 8, 16, 1, 0)

# Keep the global batch at 32 sequences and the update count at 384.
for seed in range(3):
    for k in [1, 2, 8, 16]:  # k=4 already covered above
        run(seed, k, 32 // k, 16, 1, 0)
