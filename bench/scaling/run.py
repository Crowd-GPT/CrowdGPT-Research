import sys,time,csv
from pathlib import Path
src=Path('../../CrowdGPT/experiments/v2')
sys.path.insert(0,str(src.resolve()))
s=(src/'edu_lag.py').read_text().split("if __name__")[0]
s=s.replace('192*B','3072').replace('    for i,group','    elapsed=0\n    for i,group').replace('        total=torch','        torch.cuda.synchronize(); start=time.perf_counter()\n        total=torch').replace('        if (i+1)%24==0:', '''        torch.cuda.synchronize()
        elapsed+=time.perf_counter()-start
        if (i+1)*B%256==0:''').replace('            scores.append(round(evaluate(w),5))','''            ce=evaluate(w)
            writer.writerow([seed,len(alloc),B*256,i+1,(i+1)*B*256,elapsed,ce])
            f.flush()''')
s=s.replace("stream=train[torch.randperm(len(train))[:3072]].reshape(-1,B,257)", """subset=train[torch.randperm(len(train))[:3072]]
    stream=torch.cat([subset]+[subset[torch.randperm(3072)] for _ in range(B//16-1)]).reshape(192,B,257)""").replace("if (i+1)*B%256==0:", "if ((i+1)*B<=3072 and (i+1)*B%256==0) or (i+1)%12==0:")
exec(s)
with open('trace.csv','w') as f:
    writer=csv.writer(f)
    writer.writerow('seed nodes batch step tokens serial_s ce'.split())
    for seed in range(2):
        for n in (1,2,4,8,16):
            for b in sorted({16,16*n,min(128,16*n)}):
                run(seed,'muon',b,'sync',8,[b//n]*n)
