"""Run from the directory produced by fineweb_prepare.py."""

import copy
import time

import numpy as np
import torch

from tiny4096 import Tiny

T = 256


def data(name, count):
    a = torch.tensor(
        np.load(name + ".npy")[: count * T + 1], device="cuda", dtype=torch.long
    )
    return a.unfold(0, T + 1, T)


train = data("train", 12288)
val = data("val", 768)


def loss(model, batch):
    with torch.autocast("cuda", torch.bfloat16):
        logits = model(batch[:, :-1])
        return torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), batch[:, 1:].reshape(-1)
        )


@torch.no_grad()
def evaluate(model):
    return torch.stack([loss(model, b) for b in val.split(32)]).mean().item()


def run(seed, k, batch, interval, lr, beta, inner_lr=0.001, trace=None):
    torch.manual_seed(seed)
    model = Tiny().cuda()
    torch.nn.init.normal_(model.wte.weight, std=0.02)
    workers = [copy.deepcopy(model) for _ in range(k)] if k > 1 else [model]
    opts = [
        torch.optim.AdamW(w.parameters(), lr=inner_lr, betas=(0.9, 0.95), fused=True)
        for w in workers
    ]
    outer = torch.optim.SGD(model.parameters(), lr=lr, momentum=beta, nesterov=beta > 0)
    stream = train[torch.randperm(len(train))].reshape(-1, k, batch, T + 1)
    assert len(stream) % interval == 0
    timers = []
    elapsed = 0.0
    if trace:
        torch.cuda.synchronize()
        tick = time.perf_counter()
    for step, group in enumerate(stream, 1):
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        for w, opt, x in zip(workers, opts, group):
            opt.zero_grad(set_to_none=True)
            loss(w, x).backward()
            torch.nn.utils.clip_grad_norm_(w.parameters(), 1.0)
            opt.step()
        end.record()
        timers.append((start, end))
        if k > 1 and step % interval == 0:
            with torch.no_grad():
                for p, *local in zip(
                    model.parameters(), *(w.parameters() for w in workers)
                ):
                    p.grad = p - sum(local) / k
                outer.step()
                for w in workers:
                    w.load_state_dict(model.state_dict())
        if trace and step % interval == 0:
            torch.cuda.synchronize()
            elapsed += time.perf_counter() - tick
            trace(step, elapsed, evaluate(model))
            tick = time.perf_counter()
    if trace:
        return
    score = evaluate(model)
    compute = (
        sum(a.elapsed_time(b) for a, b in timers[1:])
        * len(stream)
        / (len(stream) - 1)
        / 1000
    )
    print(
        seed,
        k,
        batch,
        interval,
        lr,
        beta,
        score,
        len(stream) // interval,
        compute,
        flush=True,
    )


if __name__ == "__main__":
    print(
        "seed workers batch interval outer_lr momentum val_ce rounds serial_compute_s"
    )
    for seed in range(3):
        for config in [
            (1, 32, 1, 1, 0),
            (4, 8, 16, 0.7, 0.9),
            (4, 8, 16, 1, 0),
            (4, 8, 4, 1, 0),
            (1, 8, 1, 1, 0),
        ]:
            run(seed, *config)
