import sys,time,csv
from pathlib import Path
sys.path.insert(0,str(Path("../../CrowdGPT/experiments/v2").resolve()))
"""Run from bench. Fixed snapshot delays in server updates, shared downlink stream."""
import sys
from edu_wire import torch, Tiny, copy, wire, train, evaluate, loss

def flat(xs):
    return torch.cat([x.detach().flatten() for x in xs])

def run(seed,opt,B,mode,k,alloc=None, ef=True, grad_fmt='nvfp4', lags=None, steps=192, record=None):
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
    subset=train[torch.randperm(len(train))[:3072]]
    stream=torch.cat([subset]+[subset[torch.randperm(3072)] for _ in range(B//16-1)]).reshape(192,B,257)
    history=[flat(p).bfloat16()]
    residual=[torch.zeros_like(history[0],dtype=torch.float32) for _ in range(len(alloc[0]) if alloc and isinstance(alloc[0],list) else len(alloc) if alloc else 3)]
    scores=[]
    elapsed=0
    for i,group in enumerate(stream[:steps]):
        torch.cuda.synchronize(); start=time.perf_counter()
        total=torch.zeros_like(residual[0])
        mass=0
        for j,batch in enumerate(group.split((alloc[i] if alloc and isinstance(alloc[0],list) else alloc) or [B//2,3*B//8,B//8])):
            lag=min(i,lags[i][j]) if lags is not None else (min(i,[0,2,6][j]) if mode!='sync' else 0)
            for a,b in zip(wp,history[-1-lag].split(sizes)):
                a.detach().copy_(b.view_as(a))
            w.zero_grad(set_to_none=True)
            loss(w,batch).backward()
            share=len(batch)/B
            g=flat(v.grad for v in wp).bfloat16().float()*share
            x=g+residual[j] if ef else g
            if k:
                blocks=torch.nn.functional.pad(x,(0,(-x.numel())%2048)).view(-1,16,128)
                idx=blocks.square().sum(-1).topk(k,dim=1).indices.byte()
                ix=idx.long().unsqueeze(-1).expand(-1,-1,128)
                vals=wire(blocks.gather(1,ix).flatten(),grad_fmt)
                sent=torch.zeros_like(blocks).scatter_(1,ix,vals.float().view_as(ix)).flatten()[:x.numel()]
            else:
                sent=wire(x,grad_fmt).float()
            if ef:
                residual[j]=x-sent
            factor=1.
            if lag:
                if mode=='discard' or (mode=='cut' and lag>2):
                    factor=0.
                elif mode=='decay':
                    factor=1/(1+lag)
                elif mode=='project':
                    sent=sent-(sent@fresh).clamp_max(0)/(fresh@fresh+1e-12)*fresh
            if j==0:
                fresh=sent
            total.add_(sent,alpha=factor)
            mass+=share*factor
        for a,b in zip(p,(total/mass).split(sizes)):
            a.grad=b.view_as(a)
        torch.nn.utils.clip_grad_norm_(p,1.)
        for o in opts:
            o.step()
        ref=history[-1]
        ref=(ref+wire(flat(p)-ref.float(),'nvfp4')).bfloat16()
        history=(history+[ref])[-8:]
        torch.cuda.synchronize()
        elapsed+=time.perf_counter()-start
        if ((i+1)*B<=3072 and (i+1)*B%256==0) or (i+1)%12==0:
            for a,b in zip(wp,ref.split(sizes)):
                a.detach().copy_(b.view_as(a))
            ce=evaluate(w)
            if record is not None:
                record(i+1,ce)
                continue
            writer.writerow([seed,len(alloc),B*256,i+1,(i+1)*B*256,elapsed,ce]+([k, int(ef)] if ablate else []))
            f.flush()

if __name__ == '__main__':
    ablate = '--ablate-ef' in sys.argv
    grad_fmt = 'fp8' if '--fp8' in sys.argv else 'nvfp4'
    dense = '--dense' in sys.argv
    suffix = '_dense' if dense else ''
    with open(f'ef_ablation_{grad_fmt}{suffix}.csv' if ablate else 'trace.csv', 'w') as f:
        writer=csv.writer(f)
        writer.writerow('seed nodes batch step tokens serial_s ce'.split()+(['k','ef'] if ablate else []))
        for seed in range(2):
            if ablate:
                for k in ((0,) if dense else (8,4)):
                    for ef in (False,True):
                        run(seed,'muon',16,'sync',k,[8,8],ef=ef,grad_fmt=grad_fmt)
                continue
            for n in (1,2,4,8,16):
                for b in sorted({16,16*n,min(128,16*n)}):
                    run(seed,'muon',b,'sync',8,[b//n]*n)
