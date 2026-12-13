from pathlib import Path
import hashlib, subprocess

repos = {
    "gpt": "openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e",
    "k2": "IFM/K2-Horizon-0.9B/resolve/6b4f28e81b8a77c8b44465a93a452eea198d4ceb",
}
for line in Path("models.sha256").read_text().splitlines():
    digest, fn = line.split()
    path = Path(fn)
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        name = (
            "model-00000-of-00001.safetensors"
            if fn == "k2/model.safetensors"
            else path.name
        )
        tmp = Path(fn + ".part")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "https://huggingface.co/" + repos[path.parent.name] + "/" + name,
                "-o",
                str(tmp),
            ],
            check=True,
        )
        with tmp.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(fn)
        tmp.rename(path)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(fn)
    print("Verified", path)
