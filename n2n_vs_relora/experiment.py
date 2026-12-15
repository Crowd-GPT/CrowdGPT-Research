import math, time, json
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

D,T,B,N = 128,128,16,384
widths = [192,1152,2144,3104]
torch.set_num_threads(4)
class Linear(nn.Linear):
    def forward(self,x):
        y = super().forward(x)
        if hasattr(self,'a'):
            y = y + F.linear(F.linear(x,self.a),self.b)
        return y

    def adapt(self):
        self.a = nn.Parameter(torch.randn(32,self.in_features,device='cuda')/math.sqrt(self.in_features))
        self.b = nn.Parameter(torch.zeros(self.out_features,32,device='cuda'))

    @torch.no_grad()
    def merge(self):
        self.weight.add_(self.b @ self.a)
        del self.a,self.b

def branch(w):
    return nn.Sequential(Linear(D,w),nn.GELU(),Linear(w,D,bias=False))

class Block(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.norm = nn.LayerNorm(D)
        self.qkv = Linear(D,3*D)
        self.proj = Linear(D,D)
        self.norm2 = nn.LayerNorm(D)
        self.ff = branch(w)
        self.bias = nn.Parameter(torch.zeros(D))
        self.extra = None

    def forward(self,x):
        q,k,v = self.qkv(self.norm(x)).view(len(x),T,3,4,32).permute(2,0,3,1,4).unbind()
        y = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x = x + self.proj(y.transpose(1,2).reshape_as(x))
        h = self.norm2(x)
        z = self.ff(h)
        if self.extra is not None:
            z = z + self.extra(h)
        return x + z + self.bias

    @torch.no_grad()
    def grow(self,w):
        self.extra = branch(w-self.ff[0].out_features).cuda()
        self.extra[0].weight.normal_(0,.02)
        self.extra[0].bias.zero_()
        self.extra[2].weight.normal_(0,1e-6)

    @torch.no_grad()
    def consolidate(self):
        old,new = self.ff,self.extra
        self.ff = branch(old[0].out_features+new[0].out_features).cuda()
        self.ff[0].weight.copy_(torch.cat([old[0].weight,new[0].weight]))
        self.ff[0].bias.copy_(torch.cat([old[0].bias,new[0].bias]))
        self.ff[2].weight.copy_(torch.cat([old[2].weight,new[2].weight],1))
        self.extra = None

class GPT(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.emb = nn.Embedding(4096,D)
        self.pos = nn.Parameter(torch.randn(T,D)*.02)
        self.blocks = nn.Sequential(*(Block(w) for _ in range(4)))
        self.ln = nn.LayerNorm(D)
        for m in self.modules():
            if isinstance(m,(Linear,nn.Embedding)):
                nn.init.normal_(m.weight,std=.02)
                if getattr(m,'bias',None) is not None:
                    nn.init.zeros_(m.bias)

    def forward(self,ids):
        x = self.emb(ids[:,:-1])+self.pos
        return F.linear(self.ln(self.blocks(x)),self.emb.weight)

def loss(model,ids):
    return F.cross_entropy(model(ids).flatten(0,1),ids[:,1:].flatten())

def data(name,n):
    a = np.fromfile(name+'.bin',dtype='<u2',count=n*T+1)
    assert len(a)==n*T+1
    return torch.tensor(a.astype('int64'),device='cuda').unfold(0,T+1,T)

@torch.no_grad()
def evaluate(model):
    return torch.stack([loss(model,x) for x in val.split(B)]).mean().item()

def noise_scale(model,params):
    # Independent sequence batches. Estimate trace(Cov) / ||E[g]||^2.
    sums = [torch.zeros_like(p) for p in params]
    squares = 0
    batches = probe.split(4)
    for x in batches:
        gs = torch.autograd.grad(loss(model,x),params)
        torch._foreach_add_(sums,gs)
        squares += torch.stack(torch._foreach_norm(gs)).square().sum()
    k = len(batches)
    small = squares.item()/k
    large = torch.stack(torch._foreach_norm(sums)).square().sum().item()/k**2
    signal = (k*large-small)/(k-1)
    variance = 4*T*(small-large)*k/(k-1)
    return dict(signal=signal,variance=variance,cbs=round(variance/signal) if signal>0 else None)

def run(mode,seed):
    torch.manual_seed(seed)
    model = GPT(widths[0 if mode=='grow' else -1]).cuda()
    for i,w in enumerate(widths):
        before = evaluate(model)
        if i or mode in ('cold','cold_emb'):
            for p in model.parameters():
                p.requires_grad_(p.ndim==1)
            if mode=='cold_emb' and i==0:
                model.emb.weight.requires_grad_(True)
                model.pos.requires_grad_(True)
            if mode=='grow':
                for block in model.blocks:
                    block.grow(w)
            else:
                for m in model.modules():
                    if isinstance(m,Linear):
                        m.adapt()
        start = evaluate(model)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params,fused=True,betas=(.9,.95),weight_decay=.01)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for j in range(N):
            opt.param_groups[0]['lr'] = .001*min((j+1)/32,1)*(.55+.45*math.cos(math.pi*j/N))
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                l = loss(model,train[i*N+j])
            l.backward()
            torch.nn.utils.clip_grad_norm_(params,1.)
            opt.step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-t
        stats = noise_scale(model,params)
        if i or mode in ('cold','cold_emb'):
            if mode=='grow':
                for block in model.blocks:
                    block.consolidate()
            else:
                for m in model.modules():
                    if isinstance(m,Linear):
                        m.merge()
        end = evaluate(model)
        row = dict(mode=mode,seed=seed,stage=i+1,seconds=elapsed,pre=before,start=start,end=end,
                   total=sum(p.numel() for p in model.parameters()),trained=sum(p.numel() for p in params),**stats)
        print(json.dumps(row),flush=True)
        if seed==17:
            torch.save(model.state_dict(),f'{mode}-{i+1}.pt')

if __name__=='__main__':
    train = data('train',4*N*B+512)
    probe = train[-512:][torch.randperm(512,generator=torch.Generator().manual_seed(13))]
    train = train[:-512].reshape(4*N,B,T+1)
    val = data('val',512)
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--cold',action='store_true')
    modes = ['cold','cold_emb'] if parser.parse_args().cold else ['grow','relora']
    for seed in [17,42]:
        for mode in (modes if seed==17 else reversed(modes)):
            run(mode,seed)
