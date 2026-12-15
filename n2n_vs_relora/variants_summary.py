import math,json,csv
from statistics import mean
rows=[json.loads(l) for l in open('variants12.jsonl')]
with open('variants12.csv','w') as f:
    out=csv.DictWriter(f,fieldnames=rows[0].keys())
    out.writeheader()
    out.writerows(rows)
print('| Method | Trainable per client | CBS 17 | CBS 42 | Pooled | Final PPL | kTok/s |')
print('|---|---:|---:|---:|---:|---:|---:|')
for mode in dict.fromkeys(r['mode'] for r in rows):
    g=[r for r in rows if r['mode']==mode]
    if len(g)!=8: continue
    a,b=[r for r in g if r['stage']==1]
    pooled=(a['noise']+b['noise'])/(a['signal']+b['signal'])
    ppl=math.exp(mean(r['loss'] for r in g if r['stage']==4))
    speed=262.144/mean(r['seconds'] for r in g if r['stage']>1)
    print(f"| {mode} | {a['trained']:,} | {a['cbs']:,.0f} | {b['cbs']:,.0f} | {pooled:,.0f} | {ppl:.2f} | {speed:.1f} |")
