import numpy as np, csv, math
rng=np.random.default_rng(42)
U,D=np.array([376100,741172])/1317632
with open('network.csv','w') as f:
 w=csv.writer(f)
 w.writerow('Bparams workers topology policy relays steps batch_M PFs FLOP compute_days network_days total_days p90_days efficiency_pct upload_s download_s link_PB root_PB'.split())
 for n in [8,32,64,128,256,512,1024,2048,4096,8192,16384,32768]:
  def draw(lo,hi,a):
   return lo*(1-rng.random((128,n))*(1-(lo/hi)**a))**(-1/a)
  slow=draw(100,2000,1.6).min(1)
  r=draw(25,200,1.15).sum(1)*1e12
  for tree in [0,1,2]:
   fan,bw,root=(16,10,25) if tree==2 else (32,2,10)
   k=n; edges=n; relays=0; hop=0
   while tree and k>fan:
    k=math.ceil(k/fan); relays+=k; edges+=k; hop+=1
   # seconds per Gbit, synchronized phases on each tier
   def cost(speed):
    if not hop:return np.maximum(1000/speed,n/root)
    return np.maximum(1000/speed,fan/bw)+(hop-1)*fan/bw+max(1/bw,k/root)
   for p in [1,3,7,32]:
    P=p*1e9; F=600*P**2; c=F/r
    up=8*p*U*cost(slow/3); down=8*p*D*cost(slow)
    t=up+down+.04+hop*.005
    for policy,s in zip(["10k","1k","target80"],[10000,1000,max(1,int(np.median(c/t)/4))]):
     days=(c+s*t)/86400
     row=[p,n,["star","tree","fast"][tree],relays,s,100*P/s/1e6,np.median(r)/1e15,F,np.median(c)/86400,np.median(t)*s/86400,np.median(days),np.percentile(days,90),np.median(100*c/(c+s*t)),np.median(up),np.median(down),edges*(U+D)*P*s/1e15,k*(U+D)*P*s/1e15]
     row.insert(3,policy)
     w.writerow([v if isinstance(v,(int,str)) else '%.6g'%v for v in row])
     if tree and p==1:assert edges==n+relays
