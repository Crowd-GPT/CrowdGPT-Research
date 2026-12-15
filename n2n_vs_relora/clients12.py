from variants12 import setup,trainable,GPT,Linear,data,T
import torch,math,json,time,sys
from torch.nn.utils import parameters_to_vector

def local(base,seed,batches):
    m=setup(base,'r8',0,seed)[0]
    ps=trainable(m)
    init=parameters_to_vector(ps).detach()
    opt=torch.optim.AdamW(ps,betas=(.9,.95),weight_decay=.01,fused=True)
    for j,x in enumerate(batches):
        opt.param_groups[0]['lr']=.0002*min((j+1)*8/len(batches),1)*(.55+.45*math.cos(math.pi*j/len(batches)))
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16): loss=m(x)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ps,1.)
        opt.step()
    with torch.no_grad():
        payload=parameters_to_vector(ps)-init
        for layer in m.modules():
            if isinstance(layer,Linear): layer.merge()
    return m,payload

@torch.no_grad()
def evaluate(m):
    return torch.stack([m(x) for x in val.split(32)]).mean().item()

val=data('val',512)
train=data('more12',16384).reshape(32,32,16,T+1)
fixed='--fixed' in sys.argv
for seed in (17,42):
    base=GPT().cuda()
    base.load_state_dict(torch.load(f'long12-{seed}-fixed.pt',map_location='cpu',weights_only=True))
    initial=evaluate(base)
    for policy in ('shared','independent'):
        for count in ([1,2,4,8,16,32] if fixed else [32]):
            chunks=train[:4].flatten(0,1).chunk(count) if fixed else train
            avg=GPT().cuda()
            elapsed=0
            for i,batches in enumerate(chunks):
                key=seed*1000+(i if policy=='independent' else 0)
                torch.cuda.synchronize()
                start=time.perf_counter()
                m,payload=local(base,key,batches)
                torch.cuda.synchronize()
                elapsed+=time.perf_counter()-start
                if not fixed and policy=='independent' and i==1:
                    _,repeat=local(base,key,batches)
                    altered=payload.clone()
                    altered[::1000]+=.001
                    print(json.dumps(dict(policy='audit',seed=seed,exact=torch.equal(repeat,payload),max_error=(payload-repeat).abs().max().item(),altered_rejected=not torch.equal(repeat,altered),finite=repeat.isfinite().all().item())),flush=True)
                with torch.no_grad():
                    for p,q in zip(avg.parameters(),m.parameters()):
                        if i==0: p.copy_(q)
                        else: p.lerp_(q,1/(i+1))
                if (i+1==count if fixed else i+1 in [1,2,4,8,16,32]):
                    end=evaluate(avg)
                    print(json.dumps(dict(policy=policy,seed=seed,clients=i+1,trained=payload.numel(),steps=len(batches),tokens=(i+1)*len(batches)*2048,start=initial,end=end,seconds=elapsed)),flush=True)
