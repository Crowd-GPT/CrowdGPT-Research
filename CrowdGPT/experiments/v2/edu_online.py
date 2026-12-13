"""Causal synchronous scheduling replay. All costs in milliseconds."""
import itertools
import numpy as np

A=np.array([a for a in itertools.product(range(1,15),repeat=3) if sum(a)==16])
POLICIES=['fixed','last','ema','rls','oracle']
BASE=np.array([6.4,256/30,25.6])

def trace(seed,scenario,mbps):
    rng=np.random.default_rng(seed)
    speeds=np.tile(BASE,(192,1))
    links=np.ones_like(speeds)
    if scenario=='switch':
        speeds[np.arange(192)//12%2==1]=[12.8,5.12,25.6]
    else:
        if scenario=='bursts':
            for series in [speeds,links]:
                for i in range(0,192,16):
                    series[i:i+16,rng.integers(3)]*=rng.uniform(1.5,3)
        speeds*=rng.lognormal(0,.18,speeds.shape)
        links*=rng.lognormal(0,.12,links.shape)
    network=20+11858.752/np.minimum(2000/3,mbps/links)
    return np.column_stack([speeds,network])

def replay(data,mbps):
    # Six AR predictors, one compute and one network predictor per worker.
    scale=np.r_[BASE,np.full(3,20+11858.752/min(2000/3,mbps))]
    prev=ema=np.ones(6)
    W=np.tile([0.,.5,.5],(6,1))
    P=np.tile(np.eye(3)*10,(6,1,1))
    results=[]
    for actual in data:
        X=np.column_stack([np.ones(6),prev,ema])
        pred=(X*W).sum(1)
        costs=(A*actual[:3]+actual[3:]).max(1)
        times=[max(actual[:3]*[8,6,2]+actual[3:])]
        for forecast in [prev,ema,pred]:
            f=scale*np.maximum(.1,forecast)
            idx=(A*f[:3]+f[3:]).max(1).argmin()
            times.append(costs[idx])
        results.append(times+[costs.min()])
        # Feedback after the barrier. Per-sequence time = compute_ms / assigned_count.
        y=actual/scale
        px=np.einsum('bij,bj->bi',P,X)
        gain=px/(.97+(X*px).sum(1))[:,None]
        W+=gain*(y-pred)[:,None]
        P=(P-gain[:,:,None]*px[:,None,:])/.97
        prev,ema=y,.3*y+.7*ema
    return np.array(results)

if __name__=='__main__':
    print('scenario Mbps policy mean_total_s mean_p95_ms wins_vs_ema')
    for case in ['switch','noise','bursts']:
        for mbps in [10,100,1000]:
            trials=np.array([replay(trace(s,case,mbps),mbps) for s in range(1 if case=='switch' else 30)])
            assert (trials[:,:,-1:]<=trials+1e-8).all()
            totals=trials.sum(1)/1000
            for j,name in enumerate(POLICIES):
                print(case,mbps,name,round(totals[:,j].mean(),3),round(np.percentile(trials[:,:,j],95,axis=1).mean(),2),int((totals[:,j]<totals[:,2]).sum()))
