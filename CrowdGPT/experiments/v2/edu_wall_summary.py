import matplotlib.pyplot as plt
import pandas as pd

data = pd.read_csv("wall.txt", sep=" ")
fig, axs = plt.subplots(1, 2, figsize=(12, 5), layout="constrained", sharey=True)
for ax, link in zip(axs, ["link1_s", "link10_s"]):
    print(
        link,
        "run, serial seconds, projected seconds, tokens at 1s, CE at 1s, seconds to CE <= 6.8, seconds to CE <= 6.1",
    )
    for (k, b, lr), g in data.groupby(["workers", "batch", "lr"]):
        label = f"{k} × B{b}" + (" LR .004" if lr > 0.001 else "")
        ax.plot(g[link], g.ce, label=label, marker=".", ms=3)
        at = g[g[link] <= 1]
        print(
            label,
            *(
                round(x, 3)
                for x in [
                    g.serial_s.iloc[-1],
                    g[link].iloc[-1],
                    at.tokens.max(),
                    at.ce.iloc[-1] if len(at) else float("nan"),
                    g[g.ce <= 6.8][link].min(),
                    g[g.ce <= 6.1][link].min(),
                ]
            ),
        )
    ax.set(
        title="Shared server " + ("1" if link == "link1_s" else "10") + " Gbps",
        xlabel="Training seconds (multi-node estimated)",
    )
    ax.grid(alpha=0.25)
    ax.axvline(1, color="gray", ls="--")
    ax.legend(fontsize=8)
axs[0].set_ylabel("Validation CE · seed 0")
fig.savefig("wall.png", dpi=160)
