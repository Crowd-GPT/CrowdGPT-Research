import json, math
from statistics import mean
rows = [json.loads(l) for l in open('results.jsonl')]
assert len(rows)==16
print('# FineWeb-Edu pilot results\n')
print('Validation cross entropy in nats per token. Means across seeds 17 and 42. PPL is exp(mean loss). Times exclude evaluation, growth, merges, gradient probes and saving. CBS columns show individual gradient noise estimates in tokens.\n')
print('| Method | Stage | Merged params | Trained | Loss | PPL | Seconds | CBS 17 | CBS 42 |')
print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for mode in ['grow','relora']:
    for stage in range(1,5):
        pair = [r for r in rows if r['mode']==mode and r['stage']==stage]
        a,b = pair
        loss = mean(r['end'] for r in pair)
        t = mean(r['seconds'] for r in pair)
        print(f"| {mode} | {stage} | {a['total']:,} | {a['trained']:,} | {loss:.5f} | {math.exp(loss):.2f} | {t:.2f} | {a['cbs']} | {b['cbs']} |")
print('\n## Stage four batch sweep\n')
print('| Method | Tokens per step | Steps | Start | End | Loss reduction |')
print('|---|---:|---:|---:|---:|---:|')
for line in open('batches.jsonl'):
    r = json.loads(line)
    print(f"| {r['mode']} | {r['batch']} | {r['steps']} | {r['start']:.5f} | {r['end']:.5f} | {r['start']-r['end']:.5f} |")
print('\nMaximum absolute change in validation loss immediately after growth across six transitions was %.3g.' % max(abs(r['pre']-r['start']) for r in rows if r['mode']=='grow'))
