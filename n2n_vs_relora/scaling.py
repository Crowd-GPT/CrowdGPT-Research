from variants12 import GPT,setup,trainable,data,T
import torch,math,sys,json
# A single packed batch computes the equally weighted synchronous gradient.
val=data('val',512)
x=data('more12',16384)
x=x[torch.randperm(len(x),generator=torch.Generator().manual_seed(211))]
@torch.no_grad()
def evaluate(m):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return torch.stack([m(b) for b in val.split(64)]).mean().item()

def run(seed,n,alpha,local=1):
    base=GPT().cuda()
    base.load_state_dict(torch.load(f'long12-{seed}-fixed.pt',map_location='cpu',weights_only=True))
    m=setup(base,'r8',0,seed*1000)[0]
    params=trainable(m)
    opt=torch.optim.AdamW(params,betas=(.9,.95),weight_decay=.01,fused=True)
    initial=evaluate(m)
    for i,b in enumerate(x.split(n*local)):
        lr=.00004*n**alpha
        opt.param_groups[0]['lr']=lr*min((i+1)/8,1)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16): loss=m(b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.)
        opt.step()
        if (i+1)%8==0:
            end=evaluate(m)
            print(json.dumps(dict(seed=seed,n=n,alpha=alpha,local=local,step=i+1,lr=lr,initial=initial,end=end,gain=initial-end)),flush=True)
            if initial-end>=.06: break
        if i==511: break
if __name__=='__main__':
    for seed in (17,42):
        for n in (1,2,4,8,16,32):
            run(seed,n,.5)
