import math,time,json,copy,sys
import torch,numpy as np
from pilot12 import GPT,Linear,T,data
from torch import nn

modes=['r32','r64','r128','r256','orth32','mixed','shared','independent','full']
def setup(base,mode,stage,seed):
    models=[]
    for client in range(2 if mode in ('shared','independent') else 1):
        m=copy.deepcopy(base)
        torch.manual_seed(seed+stage*10+(client if mode=='independent' else 0))
        rank=int(mode[1:]) if mode.startswith('r') else 32
        for i,block in enumerate(m.blocks[:7]):
            if mode=='full' or (mode=='mixed' and i in ((3+2*stage)%7,(4+2*stage)%7)): continue
            for layer in block.modules():
                if isinstance(layer,Linear):
                    layer.kind='fixed'
                    layer.w.requires_grad_(False)
                    r,c=layer.w.shape
                    a=torch.randn(rank,c,device='cuda')/math.sqrt(c)
                    if mode=='orth32': a=torch.linalg.qr(a.T,mode='reduced').Q.T.contiguous()
                    layer.a=nn.Parameter(a,requires_grad=False)
                    layer.b=nn.Parameter(torch.zeros(r,rank,device='cuda'))
        models.append(m)
    return models

def trainable(m):
    return [p for p in m.parameters() if p.requires_grad]

def probe(models,x):
    params=[trainable(m) for m in models]
    maps=[{id(l.b):l.a for l in m.modules() if isinstance(l,Linear) and hasattr(l,'b')} for m in models]
    sums=None
    squares=0
    batches=x.split(16)
    for batch in batches:
        combined=[]
        for j,(m,ps,part) in enumerate(zip(models,params,batch.chunk(len(models)))):
            grads=torch.autograd.grad(m(part),ps)
            for i,(p,g) in enumerate(zip(ps,grads)):
                if id(p) in maps[j]: g=g@maps[j][id(p)]
                if j==0: combined.append(g)
                else: combined[i].add_(g)
        if len(models)>1: torch._foreach_mul_(combined,0.5)
        if sums is None: sums=[torch.zeros_like(g) for g in combined]
        torch._foreach_add_(sums,combined)
        squares+=torch.stack(torch._foreach_norm(combined)).square().sum()
    k=len(batches)
    s=squares.item()/k
    l=torch.stack(torch._foreach_norm(sums)).square().sum().item()/k**2
    signal=(k*l-s)/(k-1)
    noise=2048*k*(s-l)/(k-1)
    return dict(signal=signal,noise=noise,cbs=noise/signal if signal>0 else None)

@torch.no_grad()
def merge(base,models):
    for m in models:
        for layer in m.modules():
            if isinstance(layer,Linear): layer.merge()
    for p,*src in zip(base.parameters(),*[m.parameters() for m in models]):
        p.copy_(src[0])
        if len(src)>1: p.lerp_(src[1],.5)

def run(mode,seed):
    label=mode
    mode=label.removesuffix('_lr2')
    peak_lr=.0002 if label!=mode else .001
    base=GPT().cuda()
    base.load_state_dict(torch.load(f'long12-{seed}-fixed.pt',weights_only=True,map_location='cpu'))
    for stage in range(4):
        models=setup(base,mode,stage,seed*100)
        params=[trainable(m) for m in models]
        stats=probe(models,x) if stage==0 else {}
        torch.cuda.synchronize()
        t=time.perf_counter()
        n=64//len(models)
        for m,ps,chunk in zip(models,params,train[stage].chunk(len(models))):
            opt=torch.optim.AdamW(ps,betas=(.9,.95),weight_decay=.01,fused=True)
            for j,batch in enumerate(chunk):
                opt.param_groups[0]['lr']=peak_lr*min((j+1)*8/n,1)*(.55+.45*math.cos(math.pi*j/n))
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16): loss=m(batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ps,1.)
                opt.step()
        merge(base,models)
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-t
        with torch.no_grad(): val_loss=torch.stack([base(b) for b in val.split(32)]).mean().item()
        print(json.dumps(dict(mode=label,seed=seed,stage=stage+1,trained=sum(p.numel() for p in params[0]),loss=val_loss,seconds=elapsed,**stats)),flush=True)
        del models,params,opt,ps,m
    if seed==17: torch.save(base.state_dict(),f'variants12-{label}.pt')

if __name__=='__main__':
    ids=np.fromfile('train.bin',dtype='<u2',offset=10485760*2,count=524289)
    x=torch.tensor(ids.astype('int64'),device='cuda').unfold(0,T+1,T)
    x=x[torch.randperm(len(x),generator=torch.Generator().manual_seed(919))[:1024]]
    train=data('more12',8192).reshape(4,64,32,T+1)
    val=data('val',512)
    for seed in (17,42):
        chosen=sys.argv[1:] or modes
        for mode in (chosen if seed==17 else reversed(chosen)): run(mode,seed)
