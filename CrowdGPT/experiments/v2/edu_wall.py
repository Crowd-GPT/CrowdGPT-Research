"""Synchronized training wall clock excluding evaluation, seed 0."""

import edu_compare as bench

# Warm CUDA, AdamW and both batch shapes before starting.
full = bench.train
bench.train = full[:512]
for b in [8, 32]:
    bench.run(0, 1, b, 16, 1, 0, trace=lambda *args: None)
bench.train = full
print("workers batch lr step tokens serial_s link1_s link10_s ce")


def measure(k, b, lr):
    def record(step, elapsed, ce):
        def wall(gbps):
            if k == 1:
                return elapsed
            return elapsed / k + step / 16 * (0.02 + 4 * 1317632 * k * 8 / (gbps * 1e9))

        print(
            k,
            b,
            lr,
            step,
            step * k * b * 256,
            elapsed,
            wall(1),
            wall(10),
            ce,
            flush=True,
        )

    bench.run(0, k, b, 16, 1, 0, inner_lr=lr, trace=record)


for k, b in [(1, 32), (1, 8), (2, 8), (4, 8), (8, 8), (16, 8)]:
    measure(k, b, 0.001)
measure(16, 8, 0.004)
