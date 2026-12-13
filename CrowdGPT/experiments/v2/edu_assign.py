"""Illustrative synchronous allocation, separate from fixed-lag training."""
from statistics import mean
from itertools import product

choices=[a for a in product(range(1,15),repeat=3) if sum(a)==16]
for mbps in [10,100,1000]:
    net=.020+1.482344*8/min(mbps,2000/3)
    for policy in ['equal','base','front','adaptive']:
        history=[]
        estimate=[40000,30000,10000]
        for step in range(192):
            rates=[40000,30000,10000] if (step//12)%2==0 else [20000,50000,10000]
            def duration(a,r):
                return max(256*n/s for n,s in zip(a,r))
            alloc={'equal':[6,5,5],'base':[8,6,2],'front':[12,3,1]}.get(policy)
            if alloc is None:
                alloc=min(choices,key=lambda a:duration(a,estimate))
            history.append(duration(alloc,rates)+net)
            estimate=rates
        print(mbps,policy,round(mean(history)*1000,2),round(sum(history),2))
