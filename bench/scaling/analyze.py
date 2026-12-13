import pandas as pd
import matplotlib.pyplot as plt
d=pd.read_csv('trace.csv')
assert d.groupby(["seed","nodes","batch"]).step.max().eq(192).sum()==20 and d.ce.notna().all()
x=d.groupby(['nodes','batch','step','tokens'],as_index=False).mean().drop(columns='seed')
x['server_MB']=x.step*x.nodes*1.117272
x['nominal_TF']=6*1317632*x.tokens/1e12
for rate in [10,100,1000]:
    x[f'sec{rate}']=x.tokens/(40000*x.nodes)+x.step*(.02+8*1.117272/(2000/x.nodes).clip(upper=rate))
x.to_csv('curves.csv',index=False)
x["epochs"]=x.tokens/786432
rows=[]
fig,axes=plt.subplots(1,3,figsize=(14,4.4),layout='constrained')
for (n,b),g in x.groupby(['nodes','batch']):
    r=g.iloc[-1].to_dict()
    for key in ["ce","serial_s","sec100","step"]:
        r[key+"_epoch1"]=g.loc[g.tokens==786432,key].iloc[0]
    r['step_ms_serial']=1000*r['serial_s']/r['step']
    for target in [6.5,6.2]:
        hit=g[g.ce<=target]
        for key in ['step','sec10','sec100','sec1000','serial_s','tokens','server_MB']:
            r[f'{key}_at_{target}']=hit[key].iloc[0] if len(hit) else None
    for t in [5,10,15,20]:
        r[f'ce_at_{t}s']=g.loc[g.sec100<=t,'ce'].iloc[-1] if (g.sec100<=t).any() else None
    rows.append(r)
    if n==16:
        for ax,key,label in zip(axes,['step','tokens','sec100'],['Optimizer updates','Training tokens','Projected seconds at 100 Mbps']):
            ax.plot(g[key],g.ce,'o-',ms=4,label=f'{b:,} tokens/update')
            ax.set_xlabel(label); ax.grid(alpha=.2); ax.set_ylabel('Validation CE')
axes[0].legend()
fig.suptitle('16 workers | 2-seed mean | 192 updates')
fig.savefig('loss.png',dpi=160)
a=pd.DataFrame(rows)
a.to_csv('summary.csv',index=False)
print(a[['nodes','batch','step','serial_s','ce','sec100','sec100_at_6.2','ce_at_10s']].round(4).to_string(index=False))
assert (d.tokens==d.step*d.batch).all()
assert d.groupby(['nodes','batch','step']).seed.nunique().eq(2).all()
print(a[a.nodes==16][['batch','ce_epoch1','step_at_6.2','sec10_at_6.2','sec1000_at_6.2','ce_at_15s','ce_at_20s','serial_s_at_6.2']].round(4).to_string(index=False))
