"""Test the TCP cost of the payload sizes measured on the first local-64 delta."""
from codec_bench import benchmark
from network_bench import HERE, measure, setup
import json

codec = benchmark(HERE / "delta-17-local-64.pt")
for containers in setup("codec", 2):
    for rate in (100, 10):
        for method in ("fp32", "bf16_zstd", "int8_zstd"):
            for repeat in (1, 2):
                row = measure(containers, "codec", 2, rate, 20, codec[method], 0, repeat)
                print(json.dumps(dict(codec=method, sample=codec["file"], **row)), flush=True)
