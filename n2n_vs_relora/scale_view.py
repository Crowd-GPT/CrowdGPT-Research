import json,sys
for name in sys.argv[1:]:
    rows=[json.loads(l) for l in open(name)]
    for key in dict.fromkeys((r['seed'],r['n'],r['alpha']) for r in rows):
        g=[r for r in rows if (r['seed'],r['n'],r['alpha'])==key]
        print(key,g[-1]['step'],round(max(r['gain'] for r in g),4),[next((r['step'] for r in g if r['gain']>=t),None) for t in [.01,.015,.02,.03,.04,.05]])
