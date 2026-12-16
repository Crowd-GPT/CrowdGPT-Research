"""Measure round-delta sizes and quantization error on trained FP32 tensors."""
import json
import pathlib
import subprocess
import time

import numpy as np
import torch

BLOCK_SIZE = 256


def encode_int8(values):
    padded = np.pad(values, (0, (-values.size) % BLOCK_SIZE)).reshape(-1, BLOCK_SIZE)
    scales = (np.max(np.abs(padded), axis=1) / 127).astype("<f2")
    safe = np.where(scales > 0, scales, np.float16(1)).astype(np.float32)
    levels = np.rint(padded / safe[:, None]).clip(-127, 127).astype("i1")
    return scales, levels


def zstd(payload):
    return subprocess.run(["zstd", "-q", "-3", "-c"], input=payload, capture_output=True, check=True).stdout


def benchmark(path):
    values = torch.load(path, map_location="cpu", weights_only=True).numpy()
    start = time.perf_counter()
    scales, levels = encode_int8(values)
    int8 = zstd(scales.tobytes() + levels.tobytes())
    codec_s = time.perf_counter() - start
    decoded = (levels.astype(np.float32) * scales.astype(np.float32)[:, None]).ravel()[:values.size]
    bf16 = torch.from_numpy(values).to(torch.bfloat16).view(torch.int16).numpy().astype("<i2")
    return dict(file=path.name, elements=values.size, fp32=values.nbytes,
                bf16=bf16.nbytes, bf16_zstd=len(zstd(bf16.tobytes())),
                int8_zstd=len(int8), int8_encode_seconds=codec_s,
                int8_rel_l2=float(np.linalg.norm(decoded - values) / np.linalg.norm(values)),
                int8_max_abs=float(np.max(np.abs(decoded - values))))


if __name__ == "__main__":
    for path in sorted(pathlib.Path(".").glob("delta-*.pt")):
        print(json.dumps(benchmark(path)))
