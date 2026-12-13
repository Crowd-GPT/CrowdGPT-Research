# CrowdGPT research package

Extract into a fresh directory. Use Python 3.12 on Linux with DejaVu fonts. All files use relative paths. The two PDF volumes are built with ReportLab. For a CPU-only reconstruction run the following from this directory.

```sh
python -m pip install numpy==2.5.5 matplotlib==3.11.2 reportlab==5.1.3
python project.py
python audit.py
python verify_ef.py
python strategy.py
python registry.py
python charts.py
python book.py
```

The four raw CSVs gpt, random, k2 and refresh are frozen-weight GPU measurements. summary.csv contains historical small-model training results. plans.csv contains the new staged estimates. The 5,760 rows of projection.csv are separate fixed-policy controls. The two volumes use K2 as the primary proxy. Run scripts on copies to preserve the original CPU timings. charts.py shows fixed controls.

For GPU measurements consult volume 01 page 18 and versions.txt. Use a GPU-compatible PyTorch environment. The included train.npy is the exact first 300,000 pilot token IDs decoded by packets.py using edu4096.json. Source is the FineWeb-Edu pilot. No full training dataset or model weights are bundled. fetch.py retrieves the two public snapshots with curl, verifying each against the original file hashes. Review downloaded custom Python before executing it. Run packets.py gpt random then packets.py k2 as separate processes. The included validation script check.py optionally needs pymupdf and pillow and writes contact sheets to /tmp.

No production distributed trainer is included. The future-trial registry contains 12 screening arms and 24 confirmation slots. Resolve screen_rank_1 and screen_rank_2 after the LR screen. Record the actual LR before launching confirmation runs. The other experiments in volume 02 are proposed protocols.
