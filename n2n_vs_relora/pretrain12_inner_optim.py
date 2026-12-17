"""Inner optimizers for the homogeneous 12M DiLoCo scaling sweep."""

import torch


PEAK_LR = {
    "sgd_momentum": 0.1,
    "rmsprop": 0.0003,
    "adagrad": 0.01,
    "muon": 0.02,
    "adamw": 0.001,
    "soap_qr": 0.001,
}
WEIGHT_DECAY = 0.01
BETAS = (0.9, 0.95)
SOAP_BLOCK_WIDTH = 384


class SOAPQR(torch.optim.Optimizer):
    """Adam in two-sided, blockwise Shampoo bases refreshed on every step."""

    def __init__(self, parameters, lr):
        super().__init__(parameters, {"lr": lr})

    @staticmethod
    def refresh(factor, basis):
        power = factor @ basis
        order = (basis * power).sum(dim=-2).argsort(dim=-1, descending=True)
        columns = order.unsqueeze(-2).expand_as(power)
        return torch.linalg.qr(power.gather(-1, columns)).Q, order

    @torch.no_grad()
    def step(self):
        beta1, beta2 = BETAS
        for group in self.param_groups:
            lr = group["lr"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                # Every hidden matrix has one side of width 384 and a multiple
                # of that width on the other side. Batch the square blocks.
                width = SOAP_BLOCK_WIDTH
                rows, cols = parameter.shape
                gradient = parameter.grad.reshape(rows // width, width, cols // width, width)
                gradient = gradient.permute(0, 2, 1, 3).reshape(-1, width, width)
                state = self.state[parameter]
                if not state:
                    identity = torch.eye(width, device=parameter.device, dtype=parameter.dtype)
                    state.update(
                        step=0, left=torch.zeros_like(gradient), right=torch.zeros_like(gradient),
                        q_left=identity.expand_as(gradient), q_right=identity.expand_as(gradient),
                        first=torch.zeros_like(gradient), second=torch.zeros_like(gradient),
                    )
                state["step"] += 1
                step = state["step"]
                transpose = gradient.mT
                state["left"].baddbmm_(gradient, transpose, beta=beta2, alpha=1 - beta2)
                state["right"].baddbmm_(transpose, gradient, beta=beta2, alpha=1 - beta2)
                q_left, left_order = self.refresh(state["left"], state["q_left"])
                q_right, right_order = self.refresh(state["right"], state["q_right"])
                state["q_left"], state["q_right"] = q_left, q_right
                # Keep the first moment in weight coordinates. Keep the second
                # moment diagonal and reorder it along the two basis axes.
                first = state["first"].lerp_(gradient, 1 - beta1)
                second = state["second"].gather(-2, left_order.unsqueeze(-1).expand_as(gradient))
                second = second.gather(-1, right_order.unsqueeze(-2).expand_as(gradient))
                projected_grad = q_left.mT @ gradient @ q_right
                second.mul_(beta2).addcmul_(projected_grad, projected_grad, value=1 - beta2)
                state["second"] = second
                projected_first = q_left.mT @ first @ q_right / (1 - beta1 ** step)
                direction = projected_first / ((second / (1 - beta2 ** step)).sqrt() + 1e-8)
                delta = q_left @ direction @ q_right.mT
                delta = delta.reshape(rows // width, cols // width, width, width)
                parameter.mul_(1 - lr * WEIGHT_DECAY).add_(
                    delta.permute(0, 2, 1, 3).reshape_as(parameter), alpha=-lr,
                )


class InnerOptimizer:
    """Apply one schedule multiplier across optimizer-specific peak rates."""

    def __init__(self, groups):
        self.groups = groups

    def set_lr_multiplier(self, multiplier):
        for opt, peak_lr in self.groups:
            for group in opt.param_groups:
                group["lr"] = peak_lr * multiplier

    def zero_grad(self, *, set_to_none):
        for opt, _ in self.groups:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self):
        for opt, _ in self.groups:
            opt.step()


def build_inner(name, parameters, hidden_matrices):
    peak_lr = PEAK_LR[name]
    if name == "sgd_momentum":
        opt = torch.optim.SGD(parameters, lr=peak_lr, momentum=0.9, weight_decay=WEIGHT_DECAY, fused=True)
    elif name == "rmsprop":
        opt = torch.optim.RMSprop(parameters, lr=peak_lr, alpha=0.99, weight_decay=WEIGHT_DECAY, foreach=True)
    elif name == "adagrad":
        opt = torch.optim.Adagrad(parameters, lr=peak_lr, weight_decay=WEIGHT_DECAY, fused=True)
    elif name == "adamw":
        opt = torch.optim.AdamW(parameters, lr=peak_lr, betas=BETAS, weight_decay=WEIGHT_DECAY, fused=True)
    else:
        hidden_ids = {id(parameter) for parameter in hidden_matrices}
        other = [parameter for parameter in parameters if id(parameter) not in hidden_ids]
        fallback_lr = PEAK_LR["adamw"]
        fallback = torch.optim.AdamW(other, lr=fallback_lr, betas=BETAS, weight_decay=WEIGHT_DECAY, fused=True)
        if name == "muon":
            opt = torch.optim.Muon(hidden_matrices, lr=peak_lr, weight_decay=WEIGHT_DECAY)
        elif name == "soap_qr":
            opt = SOAPQR(hidden_matrices, lr=peak_lr)
        else:
            raise ValueError(f"Unknown optimizer {name}")
        return InnerOptimizer(((opt, peak_lr), (fallback, fallback_lr)))
    return InnerOptimizer(((opt, peak_lr),))


def optimizer_matrix_flops(name, hidden_matrices):
    """Count leading GEMM and explicit-Q QR terms, excluding elementwise work."""
    if name == "muon":
        return sum(
            5 * (4 * min(p.shape)**2 * max(p.shape) + 2 * min(p.shape)**3)
            for p in hidden_matrices
        )
    if name == "soap_qr":
        # Ten square GEMMs (factors, power iterations and projections) and two
        # square QR factorizations with explicit Q (~8/3 n³ FLOPs each).
        width = SOAP_BLOCK_WIDTH
        blocks = sum(p.numel() // width**2 for p in hidden_matrices)
        return blocks * (20 * width**3 + 16 * width**3 // 3)
    return 0
