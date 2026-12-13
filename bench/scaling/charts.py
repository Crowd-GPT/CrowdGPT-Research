import csv, numpy as np, matplotlib.pyplot as plt

a = list(csv.DictReader(open("measured.csv")))
b = list(csv.DictReader(open("projection.csv")))
fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
colors = ["#21445b", "#06837f", "#dc761f", "#8057a0", "#b22c49"]
for ax, m, name in zip(
    axes[0],
    ["gpt", "random", "k2"],
    ["GPT-2 pretrained", "GPT-2 random", "K2 Horizon pretrained"],
):
    for j, t in enumerate([256, 4096, 16384]):
        r = [x for x in a if x["model"] == m and int(x["tokens"]) == t]
        ax.plot(
            range(5),
            [float(x["ef_saved_pct"]) for x in r],
            "o-",
            color=colors[j],
            label=f"{t:,} tokens",
        )
    ax.set_xticks(range(5), ["100", "50", "25", "12.5", "6.25"])
    ax.set_xlabel("Blocks sent (%)")
    ax.set_title(name, weight="bold")
    ax.set_ylim(0, 35)
axes[0, 0].set_ylabel("Zstd savings (%) on rounds 2–4")
axes[0, 0].legend(frameon=False)
for ax, p in zip(axes[1], [1, 7, 32]):
    for j, (k, mode) in enumerate(
        [(50, "raw"), (50, "zstd"), (25, "zstd"), (12.5, "zstd"), (6.25, "zstd")]
    ):
        r = [
            x
            for x in b
            if x["proxy"] == "k2"
            and float(x["keep_pct"]) == k
            and x["mode"] == mode
            and int(x["P_B"]) == p
            and int(x["steps"]) == 1000
            and int(x["N"]) >= 256
        ]
        ax.plot(
            [int(x["N"]) for x in r],
            [float(x["total_days"]) for x in r],
            "o-",
            ms=4,
            color=colors[j],
            label=f"{k}% {mode}",
        )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Workers")
    ax.set_title(f"{p}B projection • 1,000 updates", weight="bold")
    ax.set_xticks([256, 1024, 4096, 16384], ["256", "1k", "4k", "16k"])
    from matplotlib.ticker import FuncFormatter

    for loc in ["major", "minor"]:
        getattr(ax.yaxis, "set_" + loc + "_formatter")(
            FuncFormatter(lambda x, pos: f"{x:g}")
        )
axes[1, 0].legend(frameon=False, fontsize=8)
axes[1, 0].set_ylabel("Days • K2 proxy, relay density 50%")
for ax in axes.flat:
    ax.grid(alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig("ef_projection.png", dpi=150)
