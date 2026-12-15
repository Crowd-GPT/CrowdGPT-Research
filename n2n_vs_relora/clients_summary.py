import json,math
from statistics import mean
for name in ['clients12','clients_fixed12']:
    rows=[json.loads(line) for line in open(name+'.jsonl')]
    print('## '+('32 steps per client' if name=='clients12' else '262,144 targets per round')+'\n')
    print('| Clients | Local steps | Total tokens | Shared PPL | Independent PPL | Loss gap 17 | Loss gap 42 |')
    print('|---:|---:|---:|---:|---:|---:|---:|')
    for n in [1,2,4,8,16,32]:
        g=[r for r in rows if r.get('clients')==n]
        a,b=[[r['end'] for r in g if r['policy']==mode] for mode in ['shared','independent']]
        print(f"| {n} | {g[0].get('steps',32)} | {g[0]['tokens']:,} | {math.exp(mean(a)):.4f} | {math.exp(mean(b)):.4f} | {b[0]-a[0]:+.7f} | {b[1]-a[1]:+.7f} |")
    print()
