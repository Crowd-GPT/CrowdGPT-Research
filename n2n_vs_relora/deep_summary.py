import json,math
rows=[json.loads(l) for l in open('syncdeep.jsonl')]
rows += [json.loads(l) for l in open('syncone.jsonl')]
for t in [.06,.08]:
    print(f'\n## Square-root LR, target drop {t}\n')
    print('| Nodes | Steps 17 | Steps 42 | Mean | Speedup | Doubling exponent |')
    print('|---|---:|---:|---:|---:|---:|')
    ref=prev=None
    for n in [1,2,4,8,16,32]:
        a,b=[next((r['step'] for r in rows if r['n']==n and r['seed']==s and r['gain']>=t),None) for s in (17,42)]
        if not a or not b:
            print(f"| {n} | {a or 'unreached'} | {b or 'unreached'} | — | — | — |")
            prev=None
            continue
        avg=(a+b)/2
        if n==1: ref=avg
        exp=f'{math.log2(prev/avg):.3f}' if prev else '—'
        speed=f"{ref/avg:.2f}" if ref else "—"
        print(f"| {n} | {a} | {b} | {avg} | {speed} | {exp} |")
        prev=avg
