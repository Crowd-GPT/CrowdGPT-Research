import pymupdf as pdf, glob, csv, math
from PIL import Image

for fn in glob.glob("*.pdf"):
    d = pdf.open(fn)
    assert len(d) == (19 if "System" in fn else 14)
    assert len(d.get_toc()) == len(d)
    out = Image.new("RGB", (5 * 180, ((len(d) + 4) // 5) * 254), "#cccccc")
    for i, p in enumerate(d):
        assert len(p.get_text()) > 500
        for w in p.get_text("words"):
            assert w[0] > 0 and w[2] < 590 and w[3] < 837, w
        pix = p.get_pixmap(matrix=pdf.Matrix(0.30, 0.30))
        out.paste(
            Image.frombytes("RGB", (pix.width, pix.height), pix.samples),
            ((i % 5) * 180, i // 5 * 254),
        )
    out.save("/tmp/" + fn + ".png")
plans = list(csv.DictReader(open("plans.csv")))
assert len(plans) == 576
for r in plans:
    assert sum(int(r[k]) for k in ["half", "quarter", "dense"]) == int(r["S"])
    assert float(r["bf16"]) > float(r["days"]) > float(r["compute"])
