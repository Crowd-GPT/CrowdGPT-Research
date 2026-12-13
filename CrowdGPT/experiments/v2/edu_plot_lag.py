from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt

rows=defaultdict(list)
for f in ['lag.txt','extra.txt','alloc.txt']:
    for line in open(f):
        s,o,b,m,k,*y=line.split()
        rows[o,b,m,int(k)].append(np.array(y,float))
fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True,layout='constrained')
for col,opt in enumerate(['muon','adamw']):
    for row,configs in enumerate([
        [('8','sync',0,'2K dense'),('16','sync',0,'4K dense'),('16','sync',8,'4K keep 50%'),('16','sync',4,'4K keep 25%')],
        [('16','keep',0,'Accept all'),('16','discard',0,'Fresh only'),('16','decay',0,'Decay'),('16','decay',8,'Decay + keep 50%'),('16','decay-12.3.1',0,'Decay + 12:3:1')]]):
        ax=axes[row,col]
        for b,m,k,label in configs:
            ys=rows[opt,b,m,k]
            assert len(ys)==2
            x=np.arange(1,9)*24*(741172+(644*k*73+4 if k else 741172))/1e6
            ax.plot(x,np.mean(ys,0),'.-',label=label)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
        ax.set_title(('Muon','AdamW')[col]+('  |  current weights','  |  lag 0, 2, 6')[row])
        if not col: ax.set_ylabel('Validation cross entropy')
        if row: ax.set_xlabel('Round-trip MB per worker')
fig.savefig('comm.png',dpi=170)
