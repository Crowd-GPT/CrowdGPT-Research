import numpy as np
def replay(n,mb,seed):
    rng=np.random.default_rng(seed)
    base=256/np.resize([40.,30.,10.],n)
    c=np.tile(base,(192,1))
    l=np.ones_like(c)
    for a in (c,l):
        for i in range(0,192,16):
            a[i:i+16,rng.integers(n)]*=rng.uniform(1.5,3)
    c*=rng.lognormal(0,.18,c.shape)
    net=20+8938.176/np.minimum(2000/n,mb/(l*rng.lognormal(0,.12,l.shape)))
    def split(x,y):
        a=np.ones(n,int)
        for _ in range(16-n):
            a[(x*(a+1)+y).argmin()]+=1
        return a
    x,y=base,0
    fixed=split(x,y)
    plans=[]
    times=[]
    for u,v in zip(c,net):
        a=split(x,y)
        plans.append(a.tolist())
        times.append([max(u*b+v) for b in (fixed,a)])
        x,y=.7*x+.3*u,.7*y+.3*v
    return plans,np.array(times)/1000
nodes=[1,2,3,4,6,8,12,16]
if __name__=='__main__':
    import sys
    if 'train' in sys.argv:
        from edu_lag import run
        for s in range(2):
            for n in [1,4,8,16]:
                run(s,'muon',16,'sync',8,replay(n,100,s)[0])
    else:
        print('Mbps nodes fixed192_s ema192_s ema144_s tok_s')
        for m in [10,100,1000]:
            for n in nodes:
                t=np.mean([replay(n,m,s)[1] for s in range(30)],0)
                print(m,n,*t.sum(0).round(3),round(t[:144,1].sum(),3),round(4096/t[:,1].mean()))
