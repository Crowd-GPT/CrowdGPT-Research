"""Single GPU synchronous simulation. q arrives during the middle round."""
from edu_wire import torch, Tiny, copy, wire, train, evaluate, loss

def flat(xs):
    return torch.cat([x.detach().flatten() for x in xs])

def run(seed,opt,B,mode,vary=False):
    torch.manual_seed(seed)
    m=Tiny().cuda()
    torch.nn.init.normal_(m.wte.weight,std=.02)
    w=copy.deepcopy(m)
    p=list(m.parameters())
    wp=list(w.parameters())
    sizes=[v.numel() for v in p]
    mat=[v for v in p if opt=='muon' and v.ndim==2 and v is not p[0]]
    opts=[torch.optim.AdamW([v for v in p if all(v is not a for a in mat)],lr=.001,betas=(.9,.95),fused=True)]
    if mat:
        opts.append(torch.optim.Muon(mat,lr=.02))
    stream=train[torch.randperm(len(train))[:1536]].reshape(-1,B,257)
    mid=len(stream)//2
    ref=flat(p).bfloat16()
    residual=[torch.zeros_like(ref,dtype=torch.float32) for _ in range(3)]
    ef=mode in ('flush','drop')
    scores=[]
    for i,group in enumerate(stream,1):
        alloc=[4,3,1] if i<=mid else [6,2]
        if vary and (i-1)//12%2:
            alloc=[2,5,1] if i<=mid else [4,4]
        total=torch.zeros_like(residual[0])
        for j,batch in enumerate(group.split([n*B//8 for n in alloc])):
            # All replicas start from the same decoded broadcast.
            w.zero_grad(set_to_none=True)
            loss(w,batch).backward()
            g=flat(v.grad for v in wp).bfloat16().float()*(len(batch)/B)
            x=g+residual[j]
            if ef and i==mid and j==1:
                debt=residual[j].norm().item()
            if mode=='flush' and i==mid and j==1:
                # Replace final compressed packet with corrected FP32, once.
                sent=x
                assert torch.equal(sent-g,residual[j]) or torch.allclose(sent-g,residual[j],atol=1e-7)
            else:
                sent=wire(x,mode if not ef else 'nvfp4').float()
            if ef:
                residual[j]=x-sent
            total.add_(sent)
        if i==mid:
            remaining=residual[1].norm().item()
            if mode=='flush':
                assert remaining==0
            del residual[1]
        for a,b in zip(p,total.split(sizes)):
            a.grad=b.view_as(a)
        torch.nn.utils.clip_grad_norm_(p,1.)
        for o in opts:
            o.step()
        master=flat(p)
        if mode in ('bf16','fp8'):
            ref=wire(master,mode)
        else:
            ref=(ref+wire(master-ref.float(),'nvfp4')).bfloat16()
        for a,b in zip(wp,ref.split(sizes)):
            a.detach().copy_(b.view_as(a))
        if i in (mid,mid+1,len(stream)):
            scores.append(evaluate(w))
    print(seed,opt,B,mode,*scores,evaluate(m),debt if ef else 0,remaining,flush=True)

if __name__=='__main__':
    print('seed opt B mode mid next final master debt remaining')
    for opt in ['muon','adamw']:
        run(0,opt,16,'bf16')
        for seed in range(2):
            for mode in ['bf16','fp8','nvfp4','drop','flush']:
                run(seed,opt,8,mode)

def variable_speed():
    for opt in ['muon','adamw']:
        for mode in ['bf16','nvfp4','drop','flush']:
            run(0,opt,8,mode,True)
