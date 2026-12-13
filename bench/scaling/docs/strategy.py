import numpy as np, csv, math

# price the staged deployment using the same worker populations as project.py
plans = {1: (256, 100), 3: (512, 30), 7: (1024, 20), 32: (4096, 10)}
grid = [8, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]


def simulate():
    rng = np.random.default_rng(42)
    measured = list(csv.DictReader(open("measured.csv")))
    for n in grid:

        def draw(a, b, e):
            return a * (1 - rng.random((128, n)) * (1 - (a / b) ** e)) ** (-1 / e)

        slow = draw(100, 2000, 1.6).min(1)
        speed = draw(25, 200, 1.15).sum(1) * 1e12
        layers = []
        k = n
        while k > 16:
            k = math.ceil(k / 16)
            layers.append(k)
        h = len(layers)
        L = (h - 1) * 1.6 + max(0.1, k / 25) if h else 0
        for p, (target, pct) in plans.items():
            for s in [1000, 2500, 5000, 10000]:
                b = 100 * p * 1e9 / s / n
                for proxy in ["k2", "random", "gpt"]:

                    def fit(d, key):
                        rows = [
                            r
                            for r in measured
                            if r["model"] == proxy and float(r["density_pct"]) == d
                        ]
                        return np.interp(
                            np.log2(b), [8, 12, 14], [float(r[key]) for r in rows]
                        )

                    early = s * pct // 100
                    counts = [
                        early - early // 48,
                        s - early - s // 48 + early // 48,
                        s // 48,
                    ]
                    wire = cpu = 0
                    for d, count in zip([50, 25, 100], counts):
                        raw = 0.5625 if d == 100 else 0.5703125 * d / 100
                        wire += count * raw * (1 - fit(d, "ef_saved_pct") / 100)
                        cpu += p * count * raw * fit(d, "ef_cpu_s_GB")
                    relay = (s - s // 48) * 0.28515625 + s // 48 * 0.5625
                    c = 600 * (p * 1e9) ** 2 / speed
                    up = 8 * p * (wire * 3000 / slow + relay * L)
                    down = 8 * p * s * 0.5625 * (1000 / slow + L)
                    t = c + up + down + cpu + s * (0.04 + 0.005 * h)

                    def traffic(d):
                        return (
                            p
                            * (
                                n * wire
                                + sum(layers) * relay
                                + (n + sum(layers)) * s * d
                            )
                            / 1e6
                        )

                    med = np.median
                    yield dict(
                        P=p,
                        N=n,
                        S=s,
                        proxy=proxy,
                        selected=int(n == target),
                        tiers="/".join(map(str, layers)),
                        local=b,
                        half=counts[0],
                        quarter=counts[1],
                        dense=counts[2],
                        compute=med(c) / 86400,
                        up=med(up) / 86400,
                        down=med(down) / 86400,
                        cpu=cpu / 86400,
                        days=med(t) / 86400,
                        p90=np.percentile(t, 90) / 86400,
                        bf16=med(t + down * (2 / 0.5625 - 1)) / 86400,
                        PB=traffic(0.5625),
                        PB16=traffic(2),
                        workerGB=p * wire / s,
                        rootTB=k * p * (relay + s * 0.5625) / 1000,
                        eff=med(c / t) * 100,
                    )


if __name__ == "__main__":
    rows = list(simulate())
    with open("plans.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r["selected"] and r["proxy"] == "k2" and r["S"] == 1000:
            print(r)
