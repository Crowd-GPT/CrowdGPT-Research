"""Estimate synchronous round times with a shared server link."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_csv("scale.txt", sep=" ")
fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
for name, rows in [
    ("Local batch 8", df[df.batch == 8]),
    ("Global batch 32", df[df.batch * df.workers == 32]),
]:
    stats = rows.groupby("workers").agg(
        ce=("val_ce", "mean"),
        sd=("val_ce", "std"),
        seconds=("serial_compute_s", "median"),
        rounds=("rounds", "first"),
    )
    k = stats.index.to_numpy()
    stats["ppl"] = np.exp(stats.ce)
    stats.loc[1, "rounds"] = 0
    stats["ideal_s"] = stats.seconds / k
    for gbps in [1, 10]:
        # BF16 download and upload, serialized at the coordinator
        seconds = stats.ideal_s + stats["rounds"] * (
            0.02 + 4 * 1317632 * k * 8 / (gbps * 1e9)
        )
        stats[f"x{gbps}Gbps"] = seconds.loc[1] / seconds
    print(name, stats.round(4), sep="\n")
    axes[0].errorbar(k, stats.ce, yerr=stats.sd, marker="o", label=name)
    axes[1].plot(k, stats.x10Gbps, "o-", label=name + " (10 Gbps)")
    axes[1].plot(k, stats.x1Gbps, "s--", label=name + " (1 Gbps)")
for ax, title in zip(
    axes, ["Validation CE (mean ± SD)", "Estimated speedup vs. one node"]
):
    ax.set(xlabel="Workers", title=title, xticks=k)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
fig.savefig("scale.png", dpi=160)
