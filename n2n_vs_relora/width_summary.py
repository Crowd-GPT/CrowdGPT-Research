import csv,json,math
from width import sizes

rows=[json.loads(line) for line in open('width.jsonl')]
print('| Method | Stage | Hidden | FFN | Merged | Trainable | Token | Position | Other matrices | LN and biases |')
print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
with open('width_params.csv','w') as file:
    out=csv.writer(file)
    out.writerow(['mode','stage','hidden','ffn','merged','trainable','token','position','other_2d','ln_and_bias'])
    for mode in ['width','embed_lora']:
        for i in range(4):
            a,b = [r for r in rows if r['mode']==mode and r['stage']==i+1]
            d,f = sizes[i if mode=='width' else -1]
            diff = d-(sizes[i-1][0] if i else 0)
            tok,pos = [n*diff if mode=='width' else 32*(n+d) for n in (4096,128)]
            vec = 38*d+4*f
            other = a['trained']-tok-pos-vec
            assert a['trained']==b['trained']
            vals = [i+1,d,f,a['total'],a['trained'],tok,pos,other,vec]
            out.writerow([mode,*vals])
            print('|',mode,'|',' | '.join(f'{v:,}' for v in vals),'|')
print('\n## Validation and gradient noise\n')
print('| Method | Stage | Loss | PPL | CBS 17 | CBS 42 | Mean seconds |')
print('|---|---:|---:|---:|---:|---:|---:|')
for mode in ['width','embed_lora']:
    for i in range(4):
        a,b = [r for r in rows if r['mode']==mode and r['stage']==i+1]
        loss = (a['end']+b['end'])/2
        print(f"| {mode} | {i+1} | {loss:.5f} | {math.exp(loss):.2f} | {a['cbs']} | {b['cbs']} | {(a['seconds']+b['seconds'])/2:.2f} |")
print('\nMaximum absolute validation loss change at expansion was %.3g.' % max(abs(r['pre']-r['start']) for r in rows if r['mode']=='width'))
print('\n## Stage four sweep\n')
print('| Method | Batch tokens | Loss reduction |')
print('|---|---:|---:|')
for line in open('width_batches.jsonl'):
    r=json.loads(line)
    print(f"| {r['mode']} | {r['batch']} | {r['start']-r['end']:.5f} |")
