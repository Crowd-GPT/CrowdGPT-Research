import math,json
from statistics import mean
rows = [json.loads(line) for f in ('results','cold') for line in open(f+'.jsonl')]
print('| Recipe | Stage | Trainable | Mean loss | PPL | CBS 17 | CBS 42 | Seconds |')
print('|---|---:|---:|---:|---:|---:|---:|---:|')
for mode in ('grow','relora','cold','cold_emb'):
    for i in range(1,5):
        a,b = sorted([r for r in rows if r['mode']==mode and r['stage']==i],key=lambda r:r['seed'])
        loss = mean([a['end'],b['end']])
        print(f"| {mode} | {i} | {a['trained']:,} | {loss:.4f} | {math.exp(loss):.2f} | {a['cbs']} | {b['cbs']} | {(a['seconds']+b['seconds'])/2:.2f} |")
print('\n## Stage four sweep\n')
print('| Recipe | 512 | 2048 | 8192 | 16384 |')
print('|---|---:|---:|---:|---:|')
for f in ('batches','cold_batches'):
    batches = [json.loads(line) for line in open(f+'.jsonl')]
    for mode in dict.fromkeys(r['mode'] for r in batches):
        print('|',mode,'|',' | '.join(f"{r['start']-r['end']:.5f}" for r in batches if r['mode']==mode),'|')
