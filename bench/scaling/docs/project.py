import numpy as np, csv, math


def output(name, fields):
    f = open(name + ".csv", "w")
    w = csv.writer(f)
    w.writerow(fields.split())
    return w


tab = output(
    "measured",
    "model tokens density_pct cold_saved_pct ef_saved_pct ef_cpu_s_GB ef_residual_ratio raw_bytes ef_bytes",
)
lookup = {}
for model in ["gpt", "random", "k2"]:
    rows = list(csv.DictReader(open(model + ".csv")))
    assert len(rows) == 60
    for b in [256, 4096, 16384]:
        for k in [16, 8, 4, 2, 1]:
            x = [r for r in rows if int(r["tokens"]) == b and int(r["keep16"]) == k]
            raw = float(x[0]["raw"])
            z = np.array([float(r["compressed"]) / raw for r in x])
            cpu = np.median(
                [(float(r["encode"]) + float(r["decode"])) * 1e9 / raw for r in x[1:]]
            )
            risk = np.mean([float(r["residual_over_input"]) for r in x[1:]])
            tab.writerow(
                [
                    model,
                    b,
                    k * 6.25,
                    *np.round(
                        [100 * (1 - z[0]), 100 * (1 - z[1:].mean()), cpu, risk], 4
                    ),
                    int(raw),
                    round(z[1:].mean() * raw),
                ]
            )
            lookup[model, b, k] = [z[1:].mean(), cpu]


def fit(m, b, k):
    return np.array(
        [
            np.interp(np.log2(b), [8, 12, 14], v)
            for v in zip(*(lookup[m, t, k] for t in [256, 4096, 16384]))
        ]
    )


def size(k):
    return 0.5625 if k == 16 else (0.5625 + 1 / 128) * k / 16


w = output(
    "projection",
    "P_B N steps global_M mean_local_tokens proxy keep_pct mode compute_days upload_days codec_days download_days total_days p90_days traffic_PB bf16_total_days bf16_traffic_PB",
)
rng = np.random.default_rng(42)
for n in [8, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]:

    def draw(lo, hi, a):
        return lo * (1 - rng.random((128, n)) * (1 - (lo / hi) ** a)) ** (-1 / a)

    slow = draw(100, 2000, 1.6).min(1)
    rate = draw(25, 200, 1.15).sum(1) * 1e12
    h = edges = 0
    top = n
    while top > 16:
        top = math.ceil(top / 16)
        edges += top
        h += 1
    upper = (h - 1) * 1.6 + max(0.1, top / 25) if h else 0
    for p in [1, 3, 7, 32]:
        c = 600 * (p * 1e9) ** 2 / rate
        for s in [1000, 10000]:
            b = 100 * p * 1e9 / s / n
            down = 8 * p * 0.5625 * (1000 / slow + upper) * s
            for m in ["gpt", "random", "k2"]:
                for k in [16, 8, 4, 2, 1]:
                    for mode in ["raw", "zstd", "dense48", "fp32extra48"]:
                        flush = s // 48 if mode == "dense48" else 0
                        wire = cpu = 0.0
                        for keep, count in [(k, s - flush), (16, flush)]:
                            z, t = fit(m, b, keep) if mode != "raw" else (1, 0)
                            wire += size(keep) * z * count
                            cpu += size(keep) * t * count * p
                        relay = size(8) * s
                        if mode == "fp32extra48":
                            wire += 4 * (s // 48)
                            relay += 4 * (s // 48)
                        if mode == "dense48":
                            relay += (size(16) - size(8)) * flush
                        up = 8 * p * (wire * 3000 / slow + relay * upper)
                        total = (c + up + cpu + down + s * (0.04 + 0.005 * h)) / 86400
                        w.writerow(
                            [
                                p,
                                n,
                                s,
                                100 * p * 1000 / s,
                                round(b),
                                m,
                                6.25 * k,
                                mode,
                                *np.round(
                                    [
                                        np.median(c) / 86400,
                                        np.median(up) / 86400,
                                        cpu / 86400,
                                        np.median(down) / 86400,
                                        np.median(total),
                                        np.percentile(total, 90),
                                        p
                                        * (
                                            n * wire
                                            + edges * relay
                                            + (n + edges) * 0.5625 * s
                                        )
                                        / 1e6,
                                        np.median(
                                            total + down * (2 / 0.5625 - 1) / 86400
                                        ),
                                        p
                                        * (
                                            n * wire
                                            + edges * relay
                                            + (n + edges) * 2 * s
                                        )
                                        / 1e6,
                                    ],
                                    6,
                                ),
                            ]
                        )
