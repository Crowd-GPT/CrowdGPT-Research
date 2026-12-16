"""One-round codec and speed-adaptive assignment probes, without Docker."""
import json

import torch
from torch.nn.utils import parameters_to_vector

from codec_compare import FORMATS, quantize
from learning_bench import STEPS, evaluate, install, load_model, optimizer, step, trainable
from pilot12 import data

WORK = (("equal", 64, 64), ("adaptive-2x", 85, 43), ("adaptive-4x", 102, 26))
WORKER_TOKENS = 2048


def train_worker(seed, batches):
    worker = load_model(seed)
    params = trainable(worker)
    initial = parameters_to_vector(params).detach()
    opt = optimizer(params)
    for index, batch in enumerate(batches):
        step(worker, params, opt, batch, index)
    return (parameters_to_vector(params).detach() - initial).cpu()


def main():
    train = data("more12", STEPS * 2 * 16)
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(211))
    batches = train[order[:128 * 16]].reshape(128, 16, -1)
    validation = data("val", 512)
    for seed in (17, 42):
        model = load_model(seed)
        params = trainable(model)
        base = parameters_to_vector(params).detach()
        initial = evaluate(model, validation)
        for scenario, fast, slow in WORK:
            first = train_worker(seed, batches[:fast])
            second = train_worker(seed, batches[fast:])
            for codec in (["fp32", *FORMATS] if scenario == "equal" else ["fp32"]):
                if codec == "fp32":
                    decoded_first, decoded_second = first, second
                else:
                    decoded_first, _ = quantize(first, codec)
                    decoded_second, _ = quantize(second, codec)
                combined = (decoded_first * fast + decoded_second * slow) / (fast + slow)
                install(base + combined.cuda(), params)
                loss = evaluate(model, validation)
                print(json.dumps(dict(seed=seed, scenario=scenario, codec=codec, worker_steps=[fast, slow],
                                      tokens=(fast+slow)*WORKER_TOKENS, initial=initial, val=loss)), flush=True)


if __name__ == "__main__":
    main()
