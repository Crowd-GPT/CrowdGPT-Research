"""Controlled snapshot replay. Run from bench/scaling."""
import csv
import math
import random

from train_scaling import run

steps = 48
rng = random.Random(0)
sizes = [rng.randint(2, 8) for _ in range(steps)]
delay = [rng.random() for _ in sizes]

with open('async_smoke.csv', 'w', newline='') as output:
    writer = csv.writer(output, lineterminator='\n')
    writer.writerow(['arm', 'step', 'tokens', 'mean_token_lag', 'ce'])
    for arm, cap in zip('ABCDEF', [0, 0, 1, 3, 7, 7]):
        alloc = [[8, 8] if arm == 'A' else [n, 16-n] for n in sizes]
        lags = [[0, min(i, int(u*(cap+1)))] for i, u in enumerate(delay)]

        def record(step, ce):
            assert math.isfinite(ce)
            lag = sum(a[1]*d[1] for a, d in zip(alloc[:step], lags[:step]))
            writer.writerow([arm, step, step*4096, lag/(16*step), ce])
            output.flush()

        run(0, 'muon', 16, 'decay' if arm == 'F' else 'sync', 0,
            alloc, ef=False, lags=lags, steps=steps, record=record)
