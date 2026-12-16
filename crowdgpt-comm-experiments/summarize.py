"""Generate the experiment report from the recorded measurements."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median, mean

HERE = Path(__file__).resolve().parent


def rows(name):
    path = HERE / f"{name}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def groups(records, *fields):
    result = defaultdict(list)
    for row in records:
        result[tuple(row[field] for field in fields)].append(row)
    return result


def report():
    print("# Fixed-A Communication Experiments")
    print()
    print("The experiments ran on one RTX 3060. Network tests used real TCP transfers over isolated Docker bridges. "
          "Netem capped each worker’s egress and the server’s shared 100 Mbit/s egress. "
          "Byte counts refer to application payloads and exclude packet headers.")
    print("\n- For both seeds, DiLoCo reached a 0.08-nat validation loss reduction in 6 rounds with 64 local steps and "
          "2 rounds with 256 local steps. The 256-step schedule processed 33% more tokens and uploaded about 67% fewer bytes.")
    print("- Under identical 8-bit block settings, Int8 gave the lowest delta error and E5M2 gave the smallest compressed payload. "
          "The report also records the validation loss change after one round for all three formats.")
    print("\n## 1. Docker network measurements")
    print("\nEach worker uploaded 7,308,288 bytes and downloaded 7,308,288 bytes. The server began downloads after all workers "
          "finished uploading. Timing captured upload acknowledgment and download completion.")
    print()
    print("| Workers | Upload (Mbit/s) | Target RTT (ms) | Runs | Median slowest upload (s) | Median round (s) | Round range (s) |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    network = groups(rows("network-small"), "workers", "upload_mbit", "target_rtt_ms")
    for key, bucket in sorted(network.items()):
        durations = [r["round_s"] for r in bucket]
        print(f"| {key[0]} | {key[1]} | {key[2]} | {len(bucket)} | "
              f"{median(r['max_upload_s'] for r in bucket):.2f} | {median(durations):.2f} | "
              f"{min(durations):.2f}–{max(durations):.2f} |")
    print("\nThe next test capped the server’s shared ingress. Each worker had a 100 Mbit/s egress cap and a 20 ms target RTT.")
    print()
    print("| Workers | Shared server ingress (Mbit/s) | Runs | Median slowest upload (s) | Median round (s) |")
    print("|---:|---:|---:|---:|---:|")
    for (workers, cap), bucket in sorted(groups(rows("network-shared"), "workers", "shared_ingress_mbit").items()):
        print(f"| {workers} | {cap} | {len(bucket)} | {median(r['max_upload_s'] for r in bucket):.2f} | "
              f"{median(r['round_s'] for r in bucket):.2f} |")
    print("\nThe synthetic E8-size transfer used a 114.71 MiB upload and a 243 MiB download. Each condition ran once with one worker, "
          "a 20 ms target RTT, and a 100 Mbit/s download cap.")
    print()
    print("| Upload cap (Mbit/s) | Upload (s) | Download phase (s) | Total (s) |")
    print("|---:|---:|---:|---:|")
    for row in sorted(rows("network-e8"), key=lambda item: item["upload_mbit"]):
        print(f"| {row['upload_mbit']} | {row['max_upload_s']:.2f} | "
              f"{row['clients'][0]['after_upload_s']:.2f} | {row['round_s']:.2f} |")

    for row in rows("network-7b"):
        print(f"\nThe projected 7B SK2/Q4 payload was tested as a {row['upload_bytes'] / 2**30:.2f} GiB synthetic upload. "
              f"It took {row['max_upload_s']:.2f} seconds at {row['upload_mbit']} Mbit/s and a "
              f"{row['target_rtt_ms']} ms target RTT. This measurement covers the upload only.")
    print("\n## 2. Training with Docker and NVIDIA MPS")
    print("\nTwo GPU workers ran 64 local steps and sent FP32 deltas to the server, which returned their arithmetic mean. "
          "The workers loaded a pre-mounted checkpoint. We compared the received hashes and validation losses.")
    print()
    print("| Upload cap (Mbit/s) | Round | Aggregate hash match | Validation loss | Slowest worker compute (s) | Slowest worker sync (s) |")
    print("|---:|---:|:---:|---:|---:|---:|")
    docker_rows = rows("docker-training")
    servers = groups((r for r in docker_rows if r["role"] == "server"), "upload_mbit", "round")
    for key, workers in sorted(groups((r for r in docker_rows if r["role"] == "worker"),
                                      "upload_mbit", "round").items()):
        matches = len(workers) == 2 and len(servers[key]) == 1 and len({
            r["digest"] for r in workers + servers[key]
        }) == 1
        print(f"| {key[0]} | {key[1]} | {'Yes' if matches else 'No'} | "
              f"{mean(r['val'] for r in workers):.5f} | "
              f"{max(r['train_s'] for r in workers):.2f} | {max(r['sync_s'] for r in workers):.2f} |")

    print("\n## 3. Synchronization intervals and validation loss")
    print("\nThe single-GPU sequential simulation used seeds 17 and 42, a shared rank-8 A, and the same data order per seed. "
          "Each worker processed 2,048 tokens per step, with a combined budget of 2,097,152 tokens. The first target was a "
          "0.02-nat reduction from each seed’s starting loss. We evaluated the synchronous and 4-local-step runs every 16 steps "
          "and the other runs at round boundaries. All runs used the same learning rate after a four-step warmup. "
          "The local runs averaged both worker deltas as in FedAvg. The DiLoCo runs added server-side Nesterov momentum. "
          "Positive Δ denotes a reduction in validation loss from the starting point.")
    print()
    print("| Method | Local steps | Final Δ, seeds 17/42 | Rounds to target, seeds 17/42 | Upload to target (MB), seeds 17/42 | Mean upload (B/token) |")
    print("|---|---:|---:|---:|---:|---:|")
    sweep = groups(rows("learning"), "mode", "local_steps", "seed")
    for mode, horizon in (("sync", 1), ("local", 4), ("local", 16), ("local", 64), ("local", 256),
                          ("diloco", 64), ("diloco", 256)):
        runs = [sweep.get((mode, horizon, seed), []) for seed in (17, 42)]
        if not all(runs):
            continue
        end = [records[-1] for records in runs]
        outcome = [next((row for row in records if row["gain"] >= 0.02), None) for records in runs]
        gains = " / ".join(f"{r['gain']:+.4f}" for r in end)
        rounds = " / ".join(str(r["rounds"]) if r else "Unreached" for r in outcome)
        upload = " / ".join(f"{r['upload_bytes']/1e6:.1f}" if r else "—" for r in outcome)
        print(f"| {mode} | {horizon} | {gains} | {rounds} | {upload} | "
              f"{mean(r['upload_bytes']/r['tokens'] for r in end):.1f} |")

    print("\nWe also checked the larger 0.08-nat loss reduction used in the repository’s SCALING.md.")
    print()
    print("| Method | Local steps | Rounds to target, seeds 17/42 | Tokens to target, seeds 17/42 | Upload to target (MB), seeds 17/42 |")
    print("|---|---:|---:|---:|---:|")
    for mode, horizon in (("sync", 1), ("local", 4), ("local", 16), ("local", 64), ("local", 256),
                          ("diloco", 64), ("diloco", 256)):
        runs = [sweep.get((mode, horizon, seed), []) for seed in (17, 42)]
        if not all(runs):
            continue
        hits = [next((row for row in records if row["gain"] >= 0.08), None) for records in runs]
        rounds = " / ".join(str(r["rounds"]) if r else "Unreached" for r in hits)
        tokens = " / ".join(f"{r['tokens']:,}" if r else "—" for r in hits)
        upload = " / ".join(f"{r['upload_bytes']/1e6:.1f}" if r else "—" for r in hits)
        print(f"| {mode} | {horizon} | {rounds} | {tokens} | {upload} |")

    print("\nTo estimate communication time for the 0.02-nat target, we multiplied observed round counts by the measured median TCP "
          "round time for two workers. The estimate assumes no overlap with computation. A dash marks an unreached target.")
    print()
    print("| Method | Local steps | 100 Mbit/s (s), seeds 17/42 | 10 Mbit/s (s), seeds 17/42 |")
    print("|---|---:|---:|---:|")
    fast = network.get((2, 100, 20))
    slow = network.get((2, 10, 20))
    if fast and slow:
        meters = [median(row["round_s"] for row in group) for group in (fast, slow)]
        for mode, horizon in (("sync", 1), ("local", 4), ("local", 16), ("local", 64), ("local", 256),
                              ("diloco", 64), ("diloco", 256)):
            runs = [sweep.get((mode, horizon, seed), []) for seed in (17, 42)]
            if not all(runs):
                continue
            outcome = [next((row for row in records if row["gain"] >= 0.02), None) for records in runs]
            estimates = [" / ".join(f"{r['rounds'] * meter:.1f}" if r else "—" for r in outcome)
                         for meter in meters]
            print(f"| {mode} | {horizon} | {estimates[0]} | {estimates[1]} |")

    print("\n## 4. Compression of training deltas")
    print("\nFor each local training condition, we compressed the first worker’s delta from the first round. Int8 stored one FP16 scale "
          "per 256-value block and used Zstd level 3. This test measured payload size and reconstruction error.")
    print()
    print("| Samples | FP32 (MB) | Median BF16+Zstd (MB) | Median Int8+Zstd (MB) | Median Int8 relative L2 error |")
    print("|---:|---:|---:|---:|---:|")
    codecs = rows("codec")
    if codecs:
        print(f"| {len(codecs)} | {codecs[0]['fp32']/1e6:.3f} | "
              f"{median(r['bf16_zstd'] for r in codecs)/1e6:.3f} | "
              f"{median(r['int8_zstd'] for r in codecs)/1e6:.3f} | "
              f"{median(r['int8_rel_l2'] for r in codecs):.2%} |")

    print("\nA TCP test replayed the payload sizes from seed 17’s 64-local-step delta. We measured per-worker uploads with two workers "
          "at a 20 ms target RTT and ran each condition twice.")
    print()
    print("| Codec | Upload per worker (MB) | Upload cap (Mbit/s) | Median slowest upload (s) |")
    print("|---|---:|---:|---:|")
    for (codec, rate), bucket in sorted(groups(rows("network-codec"), "codec", "upload_mbit").items()):
        print(f"| {codec} | {bucket[0]['upload_bytes']/1e6:.3f} | {rate} | "
              f"{median(r['max_upload_s'] for r in bucket):.2f} |")

    print("\n## 5. FP8 E4M3, FP8 E5M2, and Int8 without Docker")
    print("\nThe three formats used identical 256-value blocks, BF16 scales, and Zstd level 3 on the saved first-round deltas from both seeds. "
          "The FP8 variants were E4M3FN and E5M2. Payload sizes include the scale headers.")
    print()
    print("| Format | Samples | Median Zstd payload (MB) | Median relative L2 error | Worst relative L2 error |")
    print("|---|---:|---:|---:|---:|")
    for (codec,), bucket in sorted(groups(rows("codec-compare"), "codec").items()):
        print(f"| {codec} | {len(bucket)} | {median(r['zstd_bytes'] for r in bucket)/1e6:.3f} | "
              f"{median(r['relative_l2'] for r in bucket):.2%} | {max(r['relative_l2'] for r in bucket):.2%} |")

    print("\nEach format encoded and decoded the same two worker deltas before averaging. Each worker ran 64 local steps. "
          "ΔCE is the validation cross-entropy change from the corresponding FP32 aggregation after one round.")
    print()
    print("| Format | Seed 17 ΔCE | Seed 42 ΔCE |")
    print("|---|---:|---:|")
    round_rows = groups(rows("offline-round-probe"), "scenario", "codec", "seed")
    for codec in ("e4m3", "e5m2", "int8"):
        if all(round_rows.get(("equal", codec, seed)) and round_rows.get(("equal", "fp32", seed))
               for seed in (17, 42)):
            differences = [round_rows["equal", codec, seed][0]["val"] - round_rows["equal", "fp32", seed][0]["val"]
                           for seed in (17, 42)]
            print(f"| {codec} | {differences[0]:+.6f} | {differences[1]:+.6f} |")

    print("\n## 6. Work allocation for workers with different speeds")
    print("\nWe divided the same token budget into different worker assignments on one GPU, trained for one round, and weighted each "
          "delta by its token count. For the timing model, the fast worker ran at 16 steps/s and the slow worker ran at 8 or "
          "4 steps/s. The compute times are modeled. The validation losses were measured from training.")
    print()
    print("| Fast-to-slow speed ratio | Step allocation | Compute time with equal allocation (s) | Compute time with adaptive allocation (s) | Seed 17 CE | Seed 42 CE |")
    print("|---|---:|---:|---:|---:|---:|")
    for scenario, relative, fast, slow in (("equal", 1, 64, 64), ("adaptive-2x", 2, 85, 43),
                                           ("adaptive-4x", 4, 102, 26)):
        values = [round_rows.get((scenario, "fp32", seed)) for seed in (17, 42)]
        if all(values):
            losses = [value[0]["val"] for value in values]
            print(f"| {relative}:1 | {fast}+{slow} | {64*relative/16:.2f} | "
                  f"{max(fast/16,slow*relative/16):.2f} | {losses[0]:.5f} | {losses[1]:.5f} |")

    print("\n## Raw data and reproduction")
    print("\nRun `python3 summarize.py` from this directory to regenerate the report from the included JSONL measurements. "
          "To rerun training, place the FineWeb-Edu shard referenced by [prepare.py](../n2n_vs_relora/prepare.py) here as `data.parquet`. "
          "The runner uses the repository tokenizer and generates the token binaries and initial checkpoints. "
          "On the original host these inputs and the saved tensor deltas are available in `/root/crowdgpt-comm-experiments/`. "
          "Set `PYTHON` to the Python interpreter with the benchmark dependencies when invoking the shell runners.")
    print("\n- `network-small.jsonl`, `network-e8.jsonl`, `network-shared.jsonl`, `network-7b.jsonl`, `network-codec.jsonl`, `docker-training.jsonl`, `learning.jsonl`, `codec.jsonl`, `codec-compare.jsonl`, `offline-round-probe.jsonl`")
    print("- `prepare_inputs.py` uses the repository tokenizer and the FineWeb-Edu shard verified against the repository’s SHA-256 digest. "
          "Regenerating the Fixed-A checkpoints on the RTX 3060 yielded final validation losses of 5.07786 and 5.06652 "
          "for seeds 17 and 42, respectively. See `checkpoint-sha256.txt` for the checkpoint digests.")
    print("- Experiment scripts are `network_bench.py`, `run_docker_training.sh`, `learning_bench.py`, `codec_bench.py`, and `codec_transport.py`.")
    print("- Run `codec_compare.py` and `offline_round_probe.py` directly on the host.")
    print("- `docker-mps-clients.log` records both workers connected to the MPS server. Each worker detected 14 streaming multiprocessors.")
    print("- The E8 and projected 7B transfer tests used synthetic payloads. All training ran on a single GPU and all measured TCP traffic stayed on the host.")
    print("- The training sweep used two workers. The 1–32-worker scaling exponents and replay across heterogeneous hardware in PLAN.md remain untested.")


if __name__ == "__main__":
    report()
