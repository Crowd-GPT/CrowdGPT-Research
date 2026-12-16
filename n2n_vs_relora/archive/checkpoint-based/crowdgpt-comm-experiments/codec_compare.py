"""Compare 8-bit wire encodings with common per-block scales on actual deltas."""
import json
from pathlib import Path
import time

import torch

from codec_bench import BLOCK_SIZE, zstd

FORMATS = {
    "int8": (torch.int8, 127.0),
    "e4m3": (torch.float8_e4m3fn, torch.finfo(torch.float8_e4m3fn).max),
    "e5m2": (torch.float8_e5m2, torch.finfo(torch.float8_e5m2).max),
}


def quantize(values, name):
    dtype, limit = FORMATS[name]
    padded = torch.nn.functional.pad(values, (0, (-values.numel()) % BLOCK_SIZE)).view(-1, BLOCK_SIZE)
    scale = (padded.abs().amax(dim=1) / limit).to(torch.bfloat16)
    safe_scale = torch.where(scale == 0, 1.0, scale.float())
    normalized = (padded / safe_scale[:, None]).clamp(-limit, limit)
    levels = (normalized.round() if name == "int8" else normalized).to(dtype)
    restored = (levels.float() * scale.float()[:, None]).flatten()[:values.numel()]
    if not torch.isfinite(restored).all():
        raise ValueError(f"{name} produced a nonfinite value")
    info = scale.view(torch.int16).numpy().astype("<i2", copy=False).tobytes()
    payload = info + levels.view(torch.uint8).numpy().tobytes()
    return restored, payload


def benchmark(path, name):
    original = torch.load(path, map_location="cpu", weights_only=True)
    start = time.perf_counter()
    restored, payload = quantize(original, name)
    compressed = zstd(payload)
    elapsed = time.perf_counter() - start
    error = restored - original
    return dict(sample=path.name, codec=name, block_size=BLOCK_SIZE, scale_dtype="bf16",
                raw_bytes=len(payload), zstd_bytes=len(compressed), encode_ms=elapsed*1000,
                relative_l2=(error.norm()/original.norm()).item(),
                cosine=torch.nn.functional.cosine_similarity(restored, original, dim=0).item(),
                max_abs=error.abs().max().item(),
                new_zero_fraction=((restored == 0) & (original != 0)).float().mean().item())


if __name__ == "__main__":
    torch.set_num_threads(2)
    for path in sorted(Path(".").glob("delta-*.pt")):
        for name in FORMATS:
            print(json.dumps(benchmark(path, name)), flush=True)
