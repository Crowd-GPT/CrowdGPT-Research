import torch, math, json, time
from torch import nn
import torch.nn.functional as F
import experiment as e

sizes = [(64,1280),(96,1872),(112,2576),(128,3104)]

class Matrix(nn.Module):
    def __init__(self,r,c):
        super().__init__()
        self.base = nn.Parameter(torch.randn(r,c)*.02)

    def forward(self):
        if hasattr(self,'a'):
            return self.base + self.b @ self.a
        if hasattr(self,'right'):
            top = torch.cat((self.base,self.right),1)
            return torch.cat((top,self.bottom)) if hasattr(self,'bottom') else top
        return self.base

    def adapt(self):
        r,c = self.base.shape
        self.base.requires_grad_(False)
        self.a = nn.Parameter(torch.randn(32,c,device='cuda')/math.sqrt(c))
        self.b = nn.Parameter(torch.zeros(r,32,device='cuda'))

    @torch.no_grad()
    def grow(self,old,kind):
        r,c = old.shape
        init = self.base
        self.base = nn.Parameter(old.detach(),requires_grad=False)
        right = init[:r,c:].clone()
        if kind=='embedding':
            right = old.mean(1,keepdim=True).expand_as(right).clone()
        elif kind=='output':
            right.mul_(5e-5)
        self.right = nn.Parameter(right)
        if len(init)>r:
            bottom = init[r:].clone()
            if kind=='output':
                bottom[:,:c] = old.mean(0)
                bottom[:,c:].mul_(5e-5)
            self.bottom = nn.Parameter(bottom)

class Projection(nn.Module):
    def __init__(self,c,r,kind):
        super().__init__()
        self.w = Matrix(r,c)
        self.bias = nn.Parameter(torch.zeros(r))
        self.kind = kind
    def forward(self,x):
        return F.linear(x,self.w(),self.bias)

class Block(nn.Module):
    def __init__(self,d,f):
        super().__init__()
        self.n1,self.n2 = norm(d),norm(d)
        self.qkv = nn.ModuleList(Projection(d,d,'input') for _ in range(3))
        self.out = Projection(d,d,'output')
        self.up = Projection(d,f,'input')
        self.down = Projection(f,d,'output')
    def forward(self,x):
        h = self.n1(x)
        q,k,v = [p(h).view(len(x),e.T,-1,16).transpose(1,2) for p in self.qkv]
        y = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x = x + self.out(y.transpose(1,2).reshape_as(x))
        return x + self.down(F.gelu(self.up(self.n2(x))))

def norm(d):
    return nn.LayerNorm(d,eps=1e-5*64/d)

class GPT(nn.Module):
    def __init__(self,d,f):
        super().__init__()
        self.token,self.pos = Matrix(4096,d),Matrix(e.T,d)
        self.blocks = nn.Sequential(*(Block(d,f) for _ in range(4)))
        self.final = norm(d)
    def forward(self,ids):
        table = self.token()
        h = F.embedding(ids[:,:-1],table)+self.pos()
        return F.linear(self.final(self.blocks(h)),table)

    @torch.no_grad()
    def grow(self,old):
        self.token.grow(old.token(),'embedding')
        self.pos.grow(old.pos(),'embedding')
        prev = dict(old.named_modules())
        for name,m in self.named_modules():
            if isinstance(m,Projection):
                p = prev[name]
                m.w.grow(p.w(),m.kind)
                m.bias[:len(p.bias)] = p.bias
                if m.kind=='output':
                    m.bias[len(p.bias):] = p.bias.mean()
            if isinstance(m,nn.LayerNorm):
                p = prev[name]
                n = len(p.weight)
                m.weight.zero_()
                m.weight[:n] = p.weight*math.sqrt(n/len(m.weight))
                m.bias[:n] = p.bias

    @torch.no_grad()
    def merge(self):
        for m in self.modules():
            if isinstance(m,Matrix):
                m.base = nn.Parameter(m().detach(),requires_grad=False)
                for key in ('a','b','right','bottom'):
                    if hasattr(m,key):
                        delattr(m,key)

from experiment import N,B,T,data,loss,evaluate,noise_scale

def setup(model,mode,i):
    if mode=='width' and i:
        new = GPT(*sizes[i]).cuda()
        new.grow(model)
        return new
    if mode=='embed_lora':
        for m in model.modules():
            if isinstance(m,Matrix):
                m.adapt()
    return model

def run(mode,seed):
    torch.manual_seed(seed)
    model = GPT(*sizes[0 if mode=='width' else -1]).cuda()
    for i in range(4):
        before = evaluate(model)
        model = setup(model,mode,i)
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
        model.merge()
        end = evaluate(model)
        row = dict(mode=mode,seed=seed,stage=i+1,seconds=elapsed,pre=before,start=start,end=end,
                   total=sum(p.numel() for p in model.parameters()),trained=sum(p.numel() for p in params),**stats)
        print(json.dumps(row),flush=True)
        if seed==17:
            torch.save(model.state_dict(),f'{mode}-{i+1}.pt')

if __name__=='__main__':
    train = data('train',4*N*B+512)
    e.probe = train[-512:][torch.randperm(512,generator=torch.Generator().manual_seed(13))]
    train = train[:-512].reshape(4*N,B,T+1)
    e.val = data('val',512)
    for seed in [17,42]:
        for mode in (['width','embed_lora'] if seed==17 else ['embed_lora','width']):
            run(mode,seed)
