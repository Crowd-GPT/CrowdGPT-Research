"""Replay the lag-7 smoke schedule with paired model/data seeds."""
import csv
import math
import random

from train_scaling import run

steps = 48
rng = random.Random(0)
sizes = [rng.randint(2, 8) for _ in range(steps)]
alloc = [[n, 16 - n] for n in sizes]
lags = [[0, min(i, int(rng.random() * 8))] for i in range(steps)]

with open('stale_compare.csv', 'w', newline='') as output:
    writer = csv.writer(output, lineterminator='\n')
    writer.writerow(['seed', 'policy', 'step', 'processed', 'accepted', 'ce'])
    for seed in range(3):
        for policy, limit in [('keep', 7), ('decay', 7), ('cut', 2), ('discard', 0)]:
            def record(step, ce):
                assert math.isfinite(ce)
                dropped = sum(a[1] for a, d in zip(alloc[:step], lags[:step])
                              if d[1] > limit)
                writer.writerow([seed, policy, step, step*4096,
                                 step*4096 - dropped*256, ce])
                output.flush()

            run(seed, 'muon', 16, policy, 0, alloc, ef=False,
                lags=lags, steps=steps, record=record)
