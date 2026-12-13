"""Symmetric Mbps, simultaneous clients, sequential upload and download."""

import pandas as pd

df = pd.read_csv("wall.txt", sep=" ")
for client in [10, 100, 1000, 2000]:
    print("server 2000 Mbps, client Mbps", client)
    print("k batch lr total_s to6.8_s to6.1_s")
    for (k, b, lr), g in df.groupby(["workers", "batch", "lr"]):
        seconds = g.serial_s / k
        if k > 1:
            seconds += (
                g.step / 16 * (0.02 + 4 * 1317632 * 8 / (min(client, 2000 / k) * 1e6))
            )
        print(
            k,
            b,
            lr,
            round(seconds.iloc[-1], 3),
            round(seconds[g.ce <= 6.8].min(), 3),
            round(seconds[g.ce <= 6.1].min(), 3),
        )
