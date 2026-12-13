import pandas as pd
import matplotlib.pyplot as plt
d=pd.read_csv('flush.csv')
assert d.groupby(['interval','seed']).step.max().eq(192).sum()==6
base=pd.read_csv('trace.csv').query('nodes==4 and batch==4096')
assert (d.query('interval==0').ce.to_numpy()==base.ce.to_numpy()).all()
d['count']=d.step//d.interval.where(d.interval>0,1000)
d['worker_MB']=1.117272*d.step+5.270528*d['count']
d['sec100']=d.tokens/160000+.02*d.step+8*d.worker_MB/100
g=d.groupby(['interval','step'],as_index=False).mean()
g.to_csv('flush_curves.csv',index=False)
fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
for k,a in g.groupby('interval'):
    end=a.iloc[-1]
    hit=a[a.ce<=6.2].iloc[0]
    print(k,end.ce,end.worker_MB,end.sec100,end.serial_s,hit.step,hit.sec100)
    for ax,key in zip(axes,['step','worker_MB','sec100']):
        ax.plot(a[key],a.ce,label=f'every {k}' if k else 'no flush')
        ax.set_xlabel({'step':'Updates','worker_MB':'MB per worker','sec100':'Projected seconds at 100 Mbps'}[key])
        ax.set_ylabel('Validation CE');ax.grid(alpha=.2)
axes[0].legend()
fig.savefig('flush.png',dpi=160)
print(d.query('step==192').pivot(index='seed',columns='interval',values='ce'))
