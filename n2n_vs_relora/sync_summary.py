import math,json,statistics
for name in ['sync00','sync03','sync05']:
    rows=[json.loads(line) for line in open(name+'.jsonl')]
    print(f"\n## LR exponent {rows[0]['alpha']}\n")
    print('| Nodes | Steps 17 | Steps 42 | Mean steps | Speedup | Doubling exponent | Mean tokens |')
    print('|---:|---:|---:|---:|---:|---:|---:|')
    for n in [1,2,4,8,16,32]:
        def first(seed,t):
            return next((r['step'] for r in rows if r['n']==n and r['seed']==seed and r['gain']>=t),None)
        a,b=[first(s,.02) for s in (17,42)]
        if not a or not b:
            print(f'| {n} | {a} | {b} | — | — | — | — |')
            continue
        avg=(a+b)/2
        if n==1: ref=avg
        exp=f'{math.log2(prev/avg):.3f}' if n>1 else '—'
        print(f'| {n} | {a} | {b} | {avg} | {ref/avg:.2f} | {exp} | {avg*n*2048:,.0f} |')
        prev=avg
