import torch,json,numpy as np
from pilot12 import GPT,Weight,Linear,T

offset=10485760
size=131072
ids=np.fromfile('train.bin',dtype='<u2',offset=offset*2,count=4*size+1)
x=torch.tensor(ids.astype('int64'),device='cuda').unfold(0,T+1,T)
x=x[torch.randperm(len(x),generator=torch.Generator().manual_seed(919))]
for seed in (17,42):
    for mode in ('continuous','fixed','rotate','relora'):
        for rep,chunk in enumerate(x.chunk(4)):
            m=GPT().cuda()
            m.load_state_dict(torch.load(f'long12-{seed}-{mode}.pt',weights_only=True,map_location='cpu'))
            torch.manual_seed(1100+rep)
            if mode=='rotate':
                for i,block in enumerate(m.blocks[:7]):
                    for p in block.parameters():
                        p.requires_grad_(i in (3,4) or p.ndim==1)
            if mode in ('fixed','relora'):
                for layer in m.modules():
                    if isinstance(layer,Weight) and (mode=='relora' or isinstance(layer,Linear)):
                        layer.reset(mode)
            params=[p for p in m.parameters() if p.requires_grad]
            sums=[torch.zeros_like(p) for p in params]
            squares=0
            batches=chunk.split(16)
            k=len(batches)
            for batch in batches:
                gs=torch.autograd.grad(m(batch),params)
                torch._foreach_add_(sums,gs)
                squares+=torch.stack(torch._foreach_norm(gs)).square().sum()
            small=squares.item()/k
            large=torch.stack(torch._foreach_norm(sums)).square().sum().item()/k**2
            signal=(k*large-small)/(k-1)
            noise=16*T*k*(small-large)/(k-1)
            print(json.dumps(dict(seed=seed,mode=mode,rep=rep,trained=sum(p.numel() for p in params),signal=signal,noise=noise,cbs=noise/signal if signal>0 else None)),flush=True)
            del gs,sums,params,m
