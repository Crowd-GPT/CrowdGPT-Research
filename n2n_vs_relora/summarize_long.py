import json,csv,math
from statistics import mean
rows=[json.loads(line) for line in open('long12.jsonl')]
with open('long12.csv','w') as f:
    out=csv.DictWriter(f,fieldnames=[*rows[0],'tokens','ppl'])
    out.writeheader()
    for r in rows:
        out.writerow(dict(r,tokens=r['stage']*262144,ppl=math.exp(r['loss'])))
modes=['continuous','fixed','rotate','relora']
def pair(m,i):
    return sorted([r for r in rows if r['mode']==m and r['stage']==i],key=lambda r:r['seed'])
print('| Method | Trainable | Loss 17 | Loss 42 | PPL | kTok/s | Peak MiB |')
print('|---|---:|---:|---:|---:|---:|---:|')
for m in modes:
    a,b=pair(m,40)
    group=[r for r in rows if r['mode']==m]
    speed=262.144/mean(r['seconds'] for r in group if r['stage']>1)
    print(f"| {m} | {a['trained']:,} | {a['loss']:.4f} | {b['loss']:.4f} | {math.exp((a['loss']+b['loss'])/2):.2f} | {speed:.1f} | {max(r['peak_mib'] for r in group):.1f} |")
print('\n## Validation PPL by training budget\n')
print('| Tokens | Full | Fixed-A | Rotate | ReLoRA |')
print('|---:|---:|---:|---:|---:|')
for i in range(4,41,4):
    print(f'| {i*262144:,} |',' | '.join('%.2f'%math.exp(mean(r['loss'] for r in pair(m,i))) for m in modes),'|')
print('\n## First validation loss at or below 5.5\n')
print('| Method | Steps 17 | Seconds 17 | Steps 42 | Seconds 42 |')
print('|---|---:|---:|---:|---:|')
for m in modes:
    fields=[]
    for seed in (17,42):
        t=0
        for r in rows:
            if r['mode']==m and r['seed']==seed:
                t+=r['seconds']
                if r['loss']<=5.5:
                    fields.extend([str(64*r['stage']),f'{t:.2f}'])
                    break
        else:
            fields.extend(['unreached','—'])
    print('|',m,'|',' | '.join(fields),'|')
