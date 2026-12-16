"""Compare Fixed-A synchronization schedules on one CUDA device."""
import json
import math
import time

import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from pilot12 import GPT, data
from variants12 import setup, trainable

WORKERS = 2
WORKER_TOKENS = 2048
STEPS = 512
LR = 0.00005 * math.sqrt(WORKERS)
SEEDS = (17, 42)


@torch.no_grad()
def evaluate(model, validation):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return torch.stack([model(batch) for batch in validation.split(64)]).mean().item()


def optimizer(parameters):
    return torch.optim.AdamW(parameters, betas=(0.9, 0.95), weight_decay=0.01, fused=True)


def step(model, parameters, opt, batch, index):
    opt.param_groups[0]["lr"] = LR * min((index + 1) / 4, 1)
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(batch)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(parameters, 1.0)
    opt.step()


def load_model(seed):
    base = GPT().cuda()
    base.load_state_dict(torch.load(f"long12-{seed}-fixed.pt", map_location="cpu", weights_only=True))
    return setup(base, "r8", 0, seed * 1000)[0]


@torch.no_grad()
def install(values, parameters):
    vector_to_parameters(values.clone(), parameters)


def run(seed, mode, horizon, training, validation):
    global_model = load_model(seed)
    global_params = trainable(global_model)
    if mode == "sync":
        global_opt = optimizer(global_params)
    else:
        replicas = [load_model(seed) for _ in range(WORKERS)]
        worker_params = [trainable(model) for model in replicas]
        worker_opts = [optimizer(parameters) for parameters in worker_params]
        outer = torch.optim.SGD(global_params, lr=0.5, momentum=0.7, nesterov=True) if mode == "diloco" else None
    initial = evaluate(global_model, validation)
    train_seconds = eval_seconds = 0.0
    payload = sum(parameter.numel() * parameter.element_size() for parameter in global_params)
    sample_delta = None
    for start in range(0, STEPS, horizon):
        torch.cuda.synchronize()
        begin = time.perf_counter()
        end = start + horizon
        if mode == "sync":
            step(global_model, global_params, global_opt, training[start].flatten(0, 1), start)
        else:
            values = parameters_to_vector(global_params).detach()
            updates = []
            for worker, (model, parameters, opt) in enumerate(zip(replicas, worker_params, worker_opts)):
                install(values, parameters)
                for index in range(start, end):
                    step(model, parameters, opt, training[index, worker], index)
                updates.append(parameters_to_vector(parameters).detach() - values)
            average = torch.stack(updates).mean(dim=0)
            if start == 0:
                sample_delta = updates[0]
            if outer is None:
                install(values + average, global_params)
            else:
                outer.zero_grad(set_to_none=True)
                offset = 0
                for parameter in global_params:
                    parameter.grad = -average[offset:offset + parameter.numel()].view_as(parameter)
                    offset += parameter.numel()
                outer.step()
        torch.cuda.synchronize()
        train_seconds += time.perf_counter() - begin
        if horizon < 16 and end % 16:
            continue
        eval_begin = time.perf_counter()
        loss = evaluate(global_model, validation)
        eval_seconds += time.perf_counter() - eval_begin
        rounds = end // horizon
        print(json.dumps(dict(seed=seed, mode=mode, local_steps=horizon, workers=WORKERS, step=end,
                              rounds=rounds, tokens=end * WORKERS * WORKER_TOKENS, initial=initial,
                              val=loss, gain=initial-loss, train_s=train_seconds, eval_s=eval_seconds,
                              payload_bytes=payload,
                              upload_bytes=payload * WORKERS * rounds)), flush=True)
    if sample_delta is not None:
        torch.save(sample_delta.cpu(), f"delta-{seed}-{mode}-{horizon}.pt")


def main():
    training = data("more12", STEPS * WORKERS * 16)
    order = torch.randperm(len(training), generator=torch.Generator().manual_seed(211))
    training = training[order].reshape(STEPS, WORKERS, 16, -1)
    validation = data("val", 512)
    for seed in SEEDS:
        for mode, horizon in (("sync", 1), ("local", 4), ("local", 16), ("local", 64), ("local", 256),
                              ("diloco", 64), ("diloco", 256)):
            run(seed, mode, horizon, training, validation)


if __name__ == "__main__":
    main()
