import copy
import torch
from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor
from edu_compare import Tiny, train, evaluate, loss

def wire(x, fmt):
    x = x.bfloat16()
    if fmt == 'bf16':
        return x
    peak = x.abs().amax().float().clamp_min(1e-20)
    if fmt == 'fp8':
        scale = peak / 448
        return ((x.float()/scale).to(torch.float8_e4m3fn).float()*scale).bfloat16()
    q = NVFP4Tensor.to_nvfp4(x.view(-1,128), per_tensor_scale=peak/(448*6))
    return q.dequantize(torch.bfloat16).flatten()

def run(seed, opt, up, down):
    torch.manual_seed(seed)
    m = Tiny().cuda()
    torch.nn.init.normal_(m.wte.weight,std=.02)
    w = copy.deepcopy(m)
    p = list(m.parameters())
    wp = list(w.parameters())
    matrix = [v for v in p if v.ndim==2 and v is not m.wte.weight and opt=='muon']
    rest = [v for v in p if all(v is not a for a in matrix)]
    opts = [torch.optim.AdamW(rest,lr=.001,betas=(.9,.95),fused=True)]
    if matrix:
        opts.append(torch.optim.Muon(matrix,lr=.02))
    sizes = [v.numel() for v in p]
    stream = train[torch.randperm(len(train))].reshape(-1,2,32,257)
    scores = []
    for i,group in enumerate(stream):
        weights = wire(torch.cat([v.detach().flatten() for v in p]),down)
        for a,b in zip(wp,weights.split(sizes)):
            a.detach().copy_(b.view_as(a))
        if i in (0,48,96):
            scores.append(evaluate(w))
        grads = []
        for batch in group:
            w.zero_grad(set_to_none=True)
            loss(w,batch).backward()
            grads.append(wire(torch.cat([v.grad.flatten() for v in wp]),up))
        avg = torch.stack(grads).mean(0).float()
        for a,b in zip(p,avg.split(sizes)):
            a.grad = b.view_as(a)
        torch.nn.utils.clip_grad_norm_(p,1.)
        for o in opts:
            o.step()
    weights = wire(torch.cat([v.detach().flatten() for v in p]),down)
    for a,b in zip(wp,weights.split(sizes)):
        a.detach().copy_(b.view_as(a))
    print(seed,opt,up,down,*scores,evaluate(w),evaluate(m),flush=True)

if __name__=='__main__':
    print('seed opt up down worker0 worker48 worker96 worker192 master192')
    for seed in range(2):
        for opt in ['adamw','muon']:
            for up,down in [('bf16','bf16'),('fp8','bf16'),('nvfp4','bf16'),('fp8','fp8'),('nvfp4','fp8'),('nvfp4','nvfp4')]:
                run(seed,opt,up,down)
