# Variable contributions and delayed gradients

Run `python async_smoke.py` from bench/scaling in the [EF experiment environment](EF_ABLATION.md). This replaces [async_smoke.csv](async_smoke.csv). The replay isolates optimizer behavior before adding network scheduling.

## Smoke test

Tiny 1.318M, seed 0, 48 updates of 4,096 tokens each (196,608 total). All arms share initialization, token order, Muon/AdamW and dense NVFP4 uploads and weight deltas without gradient feedback. Measure decoded worker validation CE every 12 updates and at multiples of 65,536 tokens.

Two contributions per update. A splits 16 windows equally. B–F draw the first size uniformly from 2–8 windows and assign the remaining 8–14 to the second. Each window has 256 tokens. The first contribution is always fresh. The second uses a uniform integer lag from zero through the listed cap, clipped to available history. All arms reuse the same random draws. Weight by token count, additionally dividing by 1 + lag in F, then normalize by total weight. Mean lag in the CSV uses raw token counts.

| Arm | Split | Lag cap | Mean token lag | Final CE |
|---|---|---:|---:|---:|
| A | Equal | 0 | 0 | 6.7850 |
| B | Variable | 0 | 0 | 6.7842 |
| C | Variable | 1 | 0.341 | 6.8070 |
| D | Variable | 3 | 0.990 | 6.8501 |
| E | Variable | 7 | 2.163 | 6.8851 |
| F | Variable with decay | 7 | 2.163 | 6.8595 |

A and B finished within 0.001 CE. Decay recovered 0.0256 CE versus E. One short seed cannot establish convergence or a safe lag threshold. Lag seven requires eight snapshots including the current version.

## Next experiments, in order

1. Repeat A–F at 192 updates with paired seeds 0–2. Add a control that delays the smaller contribution instead. Report paired final CE differences and tokens to CE 6.2, retaining misses. Extend close comparisons to five seeds and longer fresh data streams.
2. Simulate timestamped arrivals from 16 workers. Given measured tokens/s C, payload bytes S and uplink bytes/s U, round C×S/(0.7×U) to windows and clamp to local limits. Enforce 70% with a separate upload rate limiter and backpressure. Include download time, queueing and reconnects. Compare fixed and adaptive sizing on identical traces.
3. Validate assignment IDs, snapshot versions and window counts before acceptance. Test below-minimum, above-maximum, duplicate and falsely reported work. Bound replay cost per submission and per worker. Count only accepted tokens. Commit the entire crossing packet once at or above target, normalize by actual mass and reset. Assert overshoot below one maximum packet and reconcile token totals.
4. Compare unmodified weights, inverse-lag decay and rejection above two versions. Track raw and accepted tokens, p95 lag, rejected compute, batch overshoot, verification GPU time and bytes in both directions. Evaluate CE against processed tokens and elapsed time, including rejected work.
5. Repeat the leading configurations and synchronous baseline at 3M before a real multi-host pilot. Compare time to matched validation CE under measured asymmetric links. Check sustained upload utilization and per-worker acceptance before increasing fleet size.
