"""python edu_budget.py lag.txt [extra.txt]"""
import sys
from collections import defaultdict
import numpy as np

rows=defaultdict(list)
for path in sys.argv[1:]:
    for line in open(path):
        seed,opt,b,mode,k,*curve=line.split()
        rows[opt,int(b),mode,int(k)].append(np.array(curve,float))
down=1317632*9//16+4
print("opt B policy k seeds CE96 CE192 MB192 target step MB_target seconds_10Mbps_RTT20")
for (opt,b,mode,k),runs in sorted(rows.items()):
    up=644*k*(72+1)+4 if k else down
    mb=(up+down)/1e6
    curve=np.mean(runs,axis=0)
    target=6.2 if opt=='muon' else 6.5
    hits=np.where(curve<=target)[0]
    steps=24*(hits[0]+1) if len(hits) else np.nan
    print(opt,b,mode,k,len(runs),round(curve[3],4),round(curve[-1],4),round(192*mb,2),target,steps,round(steps*mb,2),round(steps*(mb*.8+.02),2))
