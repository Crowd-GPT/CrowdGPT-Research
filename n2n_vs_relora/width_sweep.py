import experiment as e
import torch, math, json

e.val = e.data('val',512)
offset = 3*e.N*e.B
samples = e.data('train',offset+2048)[offset:]
from width import GPT,sizes,setup
for mode in ['width','embed_lora']:
    for batch in (4,16,64,128):
        torch.manual_seed(123)
        m = GPT(*sizes[2 if mode=='width' else 3]).cuda()
        m.load_state_dict(torch.load(mode+'-3.pt',weights_only=True))
        m = setup(m,mode,3)
        params = [p for p in m.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params,fused=True,betas=(.9,.95),weight_decay=.01)
        n = len(samples)//batch
        start = e.evaluate(m)
        for j,x in enumerate(samples.split(batch)):
            opt.param_groups[0]['lr'] = .001*min(12*(j+1)/n,1)*(.55+.45*math.cos(math.pi*j/n))
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss = e.loss(m,x)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.)
            opt.step()
        print(json.dumps(dict(mode=mode,batch=batch*e.T,steps=n,start=start,end=e.evaluate(m))),flush=True)
