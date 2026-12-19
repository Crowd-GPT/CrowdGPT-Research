import sys,time,math,json,gc
import torch
from torch import nn
import torch.nn.functional as F
from experiment import data,T

D=384
B=32
N=64
class Weight(nn.Module):
    def __init__(self,r,c):
        super().__init__()
        self.w=nn.Parameter(torch.randn(r,c)*.02)
        self.kind='full'
    def reset(self,kind):
        self.kind=kind
        if kind=='full': return
        self.w.requires_grad_(False)
        r,c=self.w.shape
        if kind=='lokr':
            self.a=nn.Parameter(torch.randn(2,2,device='cuda').sign())
            self.b=nn.Parameter(torch.zeros(r//2,c//2,device='cuda'))
        else:
            self.a=nn.Parameter(torch.randn(32,c,device='cuda')/math.sqrt(c),requires_grad=kind not in ('fixed','split'))
            self.b=nn.Parameter(torch.zeros(r,32,device='cuda'))
    def forward(self):
        if self.kind=='full': return self.w
        if self.kind=='lokr': return self.w+torch.kron(self.a,self.b)
        return self.w+self.b@self.a
    @torch.no_grad()
    def merge(self):
        if self.kind!='full':
            self.w.copy_(self())
            del self.a,self.b
            self.kind='full'

class Linear(Weight):
    def __init__(self,c,r):
        super().__init__(r,c)
        self.bias=nn.Parameter(torch.zeros(r))
    def forward(self,x=None):
        if self.kind=='split' and x is not None:
            return F.linear(x,self.w,self.bias)+F.linear(F.linear(x,self.a),self.b)
        w=super().forward()
        return w if x is None else F.linear(x,w,self.bias)

class Block(nn.Module):
    def __init__(self, width=D, heads=6):
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.a,self.b=nn.LayerNorm(width),nn.LayerNorm(width)
        self.qkv=Linear(width,3*width)
        self.out=Linear(width,width)
        self.up=Linear(width,3*width)
        self.down=Linear(3*width,width)
    def forward(self,x):
        qkv = self.qkv(self.a(x)).view(len(x), T, 3, self.heads, self.head_width)
        q,k,v=qkv.permute(2,0,3,1,4).unbind()
        x=x+self.out(F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape_as(x))
        return x+self.down(F.gelu(self.up(self.b(x))))

class GPT(nn.Module):
    def __init__(self, width=D, layers=7, heads=6):
        super().__init__()
        if width % heads:
            raise ValueError("The model width must be divisible by the number of attention heads")
        self.token=Weight(4096,width)
        self.pos=Weight(T,width)
        self.blocks=nn.Sequential(*(Block(width, heads) for _ in range(layers)),nn.LayerNorm(width))
    def forward(self,x):
        w=self.token()
        h=self.blocks(F.embedding(x[:,:-1],w)+self.pos())
        return F.cross_entropy(F.linear(h,w).flatten(0,1),x[:,1:].flatten())

def run(mode,seed,stages=4,prefix="pilot12"):
    gc.collect()
    torch.manual_seed(seed)
    m=GPT().cuda()
    total=sum(p.numel() for p in m.parameters())
    for i in range(stages):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        if mode in ('rotate','embed','top'):
            for k,block in enumerate(m.blocks[:7]):
                active = (mode=='rotate' and k in ((2*i)%7,(2*i+1)%7)) or (mode=='top' and k>=5)
                for p in block.parameters():
                    p.requires_grad_(active if mode=='top' else active or p.ndim==1)
        for layer in m.modules():
            if isinstance(layer,Weight):
                kind='relora' if mode=='low_lr' else 'full' if mode in ('rotate','embed','top','continuous') else mode
                if mode in ['hybrid','fixed','split']:
                    kind=('relora' if mode=='hybrid' else mode) if isinstance(layer,Linear) else 'full'
                layer.reset(kind)
        params=[p for p in m.parameters() if p.requires_grad]
        if mode!='continuous' or i==0:
            opt=torch.optim.AdamW(params,fused=True,betas=(.9,.95),weight_decay=.01)
        for j in range(N):
            step,steps=(i*N+j,stages*N) if mode=='continuous' else (j,N)
            opt.param_groups[0]['lr']=(.0003 if mode=='low_lr' else .001)*min((step+1)/8,1)*(.55+.45*math.cos(math.pi*step/steps))
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                l=m(train[i*N+j])
            l.backward()
            torch.nn.utils.clip_grad_norm_(params,1.)
            opt.step()
        for layer in m.modules():
            if isinstance(layer,Weight): layer.merge()
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        peak=torch.cuda.max_memory_allocated()/2**20
        with torch.no_grad():
            loss=torch.stack([m(x) for x in val.split(B)]).mean().item()
        print(json.dumps(dict(mode=mode,seed=seed,stage=i+1,total=total,trained=sum(p.numel() for p in params),seconds=elapsed,peak_mib=peak,loss=loss)),flush=True)
        if mode!='continuous': del opt
        del params,l
        m.zero_grad(set_to_none=True)
    if seed==17 or stages>4: torch.save(m.state_dict(),f'{prefix}-{mode}.pt')

if __name__=='__main__':
    train=data('train',4*N*B).reshape(4*N,B,T+1)
    val=data('val',512)
    modes=sys.argv[1:] or ['full','relora','hybrid','lokr','fixed']
    for seed in [17,42]:
        for mode in (modes if seed==17 else reversed(modes)):
            run(mode,seed)
