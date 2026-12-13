# Research archive

Start with the [original report](REPORT.md) and [results index](INDEX.md). The unmodified text outputs alongside them include the original benchmark tables and timings.

## English volumes

- [System design and capacity estimates](scaling/docs/CrowdGPT_System_Design.pdf)
- [Future experiments](scaling/docs/CrowdGPT_Experiment_Plan.pdf)
- [Reproduction bundle](scaling/docs/CrowdGPT_Reproduction.zip) and [instructions](scaling/docs/README.md)

## Evidence and logs

| Study | Execution log | Primary data |
|---|---|---|
| Batch scaling | [log](scaling/log) | [Trace](scaling/trace.csv), [summary](scaling/summary.csv) |
| Residual flush | [flush.log](scaling/flush.log) | [Trace](scaling/flush.csv), [curves](scaling/flush_curves.csv) |
| GPT-2 packets | [glog](scaling/glog) | [Pretrained](scaling/gpt.csv), [random](scaling/random.csv) |
| K2 packets | [klog](scaling/klog) | [Pretrained](scaling/k2.csv), [refresh](scaling/refresh.csv) |

[Initial network estimates](scaling/network.csv), [fixed policies](scaling/projection.csv), [staged policies](scaling/docs/plans.csv) and [audit costs](scaling/audit.csv) are projections. See [packet measurements](scaling/measured.csv) for empirical inputs.

Run `sha256sum -c bench/SHA256SUMS` from the repository root to check the copied artifacts. Run experiments in a separate copy because scripts can overwrite logs and results. The legacy scripts are under `CrowdGPT/experiments/v2` relative to the repository root. Adjust the absolute source path in the original README accordingly.

The full input parquet, pretrained weight files and transient caches are excluded. The [benchmark instructions](README.md) link to the original dataset. The [fetch script](scaling/docs/fetch.py) and [hashes](scaling/docs/models.sha256) cover the model snapshots. The smaller training and validation arrays are retained.
