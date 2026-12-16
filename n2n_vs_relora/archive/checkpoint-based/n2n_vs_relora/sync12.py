from scaling import GPT,setup,trainable,data,torch,math,json,evaluate,x
import sys
def run(seed,n,alpha,deep=False):
    base=GPT().cuda()
    base.load_state_dict(torch.load(f'long12-{seed}-fixed.pt',map_location='cpu',weights_only=True))
    m=setup(base,'r8',0,seed*1000)[0]
    params=trainable(m)
    opt=torch.optim.AdamW(params,betas=(.9,.95),weight_decay=.01,fused=True)
    initial=evaluate(m)
    for i,b in enumerate(x.split(n*16)):
        lr=.00005*n**alpha
        opt.param_groups[0]['lr']=lr*min((i+1)/4,1)
        opt.zero_grad(set_to_none=True)
        for part in b.split(64):
            with torch.autocast('cuda',dtype=torch.bfloat16): loss=m(part)*len(part)/len(b)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.)
        opt.step()
        if i<24 or (i+1)%4==0:
            end=evaluate(m)
            print(json.dumps(dict(seed=seed,n=n,alpha=alpha,local=16,step=i+1,lr=lr,initial=initial,end=end,gain=initial-end)),flush=True)
            if initial-end>=(.085 if deep else .04): break
        if i==(1023 if deep else 127): break
for seed in (17,42):
    for n in ((1,) if '--one' in sys.argv else (1,2,4,8,16,32)):
        run(seed,n,float(sys.argv[1]),'--deep' in sys.argv)
