"""Regenerate the repo's Fixed-A initial checkpoints with its pinned tokenizer."""
import hashlib
from pathlib import Path

import numpy as np
import pilot12
import pyarrow.parquet as pq
from tokenizers import Tokenizer

expected = "b1ba7b2ce4cb5ea6ef42dca40263eabb85f37700d01693a68e9b30a31d78e871"
with Path("data.parquet").open("rb") as source:
    if hashlib.file_digest(source, "sha256").hexdigest() != expected:
        raise ValueError("Unexpected FineWeb-Edu shard checksum")
parquet = pq.ParquetFile("data.parquet")
batch = next(parquet.iter_batches(batch_size=10240, columns=["text"]))
docs = batch.column(0).to_pylist()
tokenizer_path = Path(__file__).resolve().parents[1] / "n2n_vs_relora" / "tokenizer.json"
tokenizer = Tokenizer.from_file(str(tokenizer_path))
for name, window in (("val", docs[:256]), ("train", docs[256:8192]), ("more12", docs[8192:])):
    path = Path(f"{name}.bin")
    if not path.exists():
        with path.open("wb") as output:
            for start in range(0, len(window), 128):
                for encoded in tokenizer.encode_batch(window[start:start + 128]):
                    np.asarray(encoded.ids + [0], dtype="<u2").tofile(output)
    print(f"{name} {path.stat().st_size // 2} tokens", flush=True)
stages = 40
pilot12.train = pilot12.data("train", stages * pilot12.N * pilot12.B).reshape(
    stages * pilot12.N, pilot12.B, pilot12.T + 1
)
pilot12.val = pilot12.data("val", 512)
for seed in (17, 42):
    if not Path(f"long12-{seed}-fixed.pt").exists():
        pilot12.run("fixed", seed, stages, f"long12-{seed}")
