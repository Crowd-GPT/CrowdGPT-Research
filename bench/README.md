# FineWeb-Edu worker simulation
 
[Analysis report](REPORT.md) · [Results index](INDEX.md)

Run in a fresh output directory. Source data is the first three row groups of
https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/000_00000.parquet
(first 2800 documents for training BPE and the LM, next 200 for validation).
The supplied edu4096.json preserves the tokenizer used in this run.

```bash
src=/workspace/CrowdGPT/experiments/v2
RAYON_NUM_THREADS=8 python "$src/fineweb_prepare.py" /path/to/000_00000.parquet
python "$src/edu_compare.py" > results.txt
python "$src/edu_scale.py" > scale.txt
python "$src/edu_summary.py" > summary.txt
python "$src/edu_lr.py" > lr.txt
```

RTX 4090, PyTorch 2.15, tokenizers 0.23.3. The initial results.txt predates
timing instrumentation and has only the first seven columns.
Tiny has tied embeddings initialized with std 0.02, no explicit positional
embeddings, causal attention and 4 blocks. Every arm processes 12288 shuffled
256-token windows once. CE covers 768 disjoint validation windows.
AdamW uses constant LR 0.001 (0.004 in lr.txt), betas 0.9/0.95, decay 0.01,
clip 1.0. Worker optimizer state persists across synchronous weight averaging.
Single-worker rounds are bookkeeping only and incur no network traffic.
This simulation excludes online staleness, redundant verification workers,
compression, server processing and variable worker speeds. Timings use median
serial CUDA event time excluding aggregation, scaled by worker count plus
one 20 ms delay per round and serialized BF16 traffic on a shared server link.
Speedup is at equal token count, not equal quality.

For wall time, run python "$src/edu_wall.py" > wall.txt followed by
python "$src/edu_wall_summary.py" > wall_summary.txt. Seed 0 only, CUDA
synchronized at each 16-step checkpoint, warm training loop including
weight averaging and copies, excluding validation, initialization and data prep.
Multi-node estimates divide this serial time by K then add network time.
This assumes perfect balance and can underestimate server costs. At a time
budget use only the latest completed checkpoint, capped at one pass.
Use wall_summary.txt for elapsed times. summary.txt uses the separate
compute-only timing method above.
Run python "$src/edu_low.py" > low.txt for a 2 Gbps symmetric server with symmetric client links.

Future work: evaluate tree-based gradient reduction and weight broadcast. Current estimates assume direct server connections.
