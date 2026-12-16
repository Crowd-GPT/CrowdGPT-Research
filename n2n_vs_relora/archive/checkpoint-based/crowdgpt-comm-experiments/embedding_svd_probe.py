"""Evaluate tied-embedding SVD approximations and projected deltas on 12M checkpoints."""
import json

import torch
from torch.nn.utils import parameters_to_vector

from learning_bench import evaluate, install, load_model, trainable
from pilot12 import data

RANKS = (8, 32, 64, 128, 256)


def low_rank(u, singular, vh, rank):
    return (u[:, :rank] * singular[:rank]) @ vh[:rank]


def main():
    validation = data("val", 512)
    for seed in (17, 42):
        model = load_model(seed)
        params = trainable(model)
        assert params[0] is model.token.w
        baseline = parameters_to_vector(params).detach()
        weight = model.token.w.detach().cpu()
        entries = weight.numel()
        delta = torch.load(f"delta-{seed}-local-64.pt", map_location="cpu", weights_only=True)
        embedding_delta = delta[:entries].view_as(weight)
        updated = baseline + delta.cuda()
        weight_svd = torch.linalg.svd(weight, full_matrices=False)
        delta_svd = torch.linalg.svd(embedding_delta, full_matrices=False)
        generator = torch.Generator().manual_seed(seed)
        basis = torch.linalg.qr(torch.randn(weight.shape[1], max(RANKS), generator=generator)).Q.T

        def measure(method, rank, embedding, starting, reference, approximation):
            values = starting.clone()
            values[:entries] = embedding.reshape(-1).cuda()
            install(values, params)
            residual = (reference - approximation).norm() / reference.norm()
            print(json.dumps(dict(seed=seed, mode=method, rank=rank, relative_l2=residual.item(),
                                  val=evaluate(model, validation))), flush=True)

        measure("checkpoint", 0, weight, baseline, weight, weight)
        measure("dense_delta", 0, weight + embedding_delta, updated, embedding_delta, embedding_delta)
        measure("frozen_embedding", 0, weight, updated, embedding_delta, torch.zeros_like(embedding_delta))
        for rank in RANKS:
            approximation = low_rank(*weight_svd, rank)
            measure("replace_embedding", rank, approximation, baseline, weight, approximation)
            for method, directions in (("weight_svd_basis", weight_svd[-1]), ("random_basis", basis)):
                restricted = directions[:rank]
                projected = (embedding_delta @ restricted.T) @ restricted
                measure(method, rank, weight + projected, updated, embedding_delta, projected)
            left = weight_svd[0][:, :rank]
            projected = left @ (left.T @ embedding_delta)
            measure("weight_svd_left_basis", rank, weight + projected, updated, embedding_delta, projected)
            approximation = low_rank(*delta_svd, rank)
            measure("delta_svd_oracle", rank, weight + approximation, updated, embedding_delta, approximation)


if __name__ == "__main__":
    main()
