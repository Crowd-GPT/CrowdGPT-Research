"""Fixed-A projection setup shared by the 12M training experiments."""

import copy
import math

import torch
from torch import nn

from pilot12 import Linear


def setup(base, mode, stage, seed, basis_rank=None, *, train_a=False):
    models = []
    for client in range(2 if mode in ("shared", "independent") else 1):
        model = copy.deepcopy(base)
        torch.manual_seed(seed + stage * 10 + (client if mode == "independent" else 0))
        rank = int(mode[1:]) if mode.startswith("r") else 32
        for i, block in enumerate(model.blocks[:7]):
            if mode == "full" or (mode == "mixed" and i in ((3 + 2 * stage) % 7, (4 + 2 * stage) % 7)):
                continue
            for layer in block.modules():
                if isinstance(layer, Linear):
                    layer.kind = "fixed"
                    layer.w.requires_grad_(False)
                    rows, cols = layer.w.shape
                    a = torch.randn(basis_rank or rank, cols, device="cuda")[:rank].contiguous()
                    a = a / math.sqrt(cols)
                    if mode == "orth32":
                        a = torch.linalg.qr(a.T, mode="reduced").Q.T.contiguous()
                    layer.a = nn.Parameter(a, requires_grad=train_a)
                    layer.b = nn.Parameter(torch.zeros(rows, rank, device="cuda"))
        models.append(model)
    return models


def trainable(model):
    return [parameter for parameter in model.parameters() if parameter.requires_grad]
