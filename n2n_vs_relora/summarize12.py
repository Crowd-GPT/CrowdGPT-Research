import json,math,csv
from statistics import mean
rows=[json.loads(line) for name in ['pilot12','extra12','split12'] for line in open(name+'.jsonl')]
with open('stages12.csv','w') as file:
    out=csv.DictWriter(file,fieldnames=list(rows[0]))
    out.writeheader()
    out.writerows(rows)
print('| Method | Trainable by stage (M) | Loss 17 | Loss 42 | PPL | kTok/s | Peak MiB |')
print('|---|---|---:|---:|---:|---:|---:|')
for mode in dict.fromkeys(r['mode'] for r in rows):
    group=[r for r in rows if r['mode']==mode]
    if len(group)!=8: continue
    a,b=[r['loss'] for r in group if r['stage']==4]
    speed=262.144/mean(r['seconds'] for r in group if r['stage']>1)
    mem=max(r['peak_mib'] for r in group)
    counts=' / '.join(f"{r['trained']/1e6:.3f}" for r in group[:4])
    print(f'| {mode} | {counts} | {a:.4f} | {b:.4f} | {math.exp((a+b)/2):.1f} | {speed:.1f} | {mem:.1f} |')
