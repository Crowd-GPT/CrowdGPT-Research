import csv, math


def rows(name):
    return list(csv.DictReader(open(name + ".csv")))


for m in ["gpt", "random", "k2", "refresh"]:
    rr = rows(m)
    assert len(rr) == (16 if m == "refresh" else 60)
    for r in rr:
        assert (
            float(r["encode"]) > 0
            and float(r["decode"]) > 0
            and 0 < float(r["residual_over_input"]) < 1
        )
        assert int(r["compressed"]) < int(r["raw"])
        if m == "refresh":
            orig = next(
                x
                for x in rows("k2")
                if x["tokens"] == "16384"
                and x["keep16"] == r["keep16"]
                and x["round"] == r["round"]
            )
            if r["round"] != "4":
                assert (
                    orig["compressed"] == r["compressed"]
                    and orig["residual_over_input"] == r["residual_over_input"]
                )
            else:
                assert int(r["raw"]) == 606536068
                print(
                    r["keep16"],
                    orig["residual_over_input"],
                    r["residual_over_input"],
                    r["compressed"],
                )
rr = rows("projection")
assert len(rr) == 5760
for r in rr:
    assert (
        float(r["bf16_total_days"]) > float(r["total_days"]) > float(r["compute_days"])
    )
    assert float(r["p90_days"]) >= float(r["total_days"])
    if (
        r["proxy"] == "k2"
        and r["steps"] == "1000"
        and r["N"] == "4096"
        and r["P_B"] == "32"
    ):
        print(
            r["mode"],
            r["keep_pct"],
            r["total_days"],
            r["bf16_total_days"],
            r["traffic_PB"],
        )
