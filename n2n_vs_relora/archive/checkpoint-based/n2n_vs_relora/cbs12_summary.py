import json
rows=[json.loads(line) for line in open('cbs12.jsonl')]
def ratio(group):
    signal=sum(r['signal'] for r in group)
    return sum(r['noise'] for r in group)/signal if signal>0 else float('nan')
print('| Method | Seed 17 | Seed 42 | Pooled tokens | Pooled / 4096 |')
print('|---|---:|---:|---:|---:|')
for mode in ['continuous','fixed','rotate','relora']:
    g=[r for r in rows if r['mode']==mode]
    assert len(g)==8
    a,b=[ratio([r for r in g if r['seed']==s]) for s in [17,42]]
    print(f'| {mode} | {a:,.0f} | {b:,.0f} | {ratio(g):,.0f} | {ratio(g)/4096:.2f} |')
