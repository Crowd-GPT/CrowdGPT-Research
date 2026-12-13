import csv, math
with open('batch_scale.csv','w') as f:
 w=csv.writer(f)
 w.writerow('B_params TFps client_Mbps workers codec comm_s compute64_s efficiency64 min_tokens80 min_tokens90'.split())
 for p in [1,3,7,32]:
  for r in [25,50,100,200]:
   for c in [10,100,1000]:
    for n in [1,2,4,8,16,20,32,64,128,256]:
     for codec,b in [('sparse50',1117272/1317632),('dense4',1.125),('bf16',4)]:
      t=.02+8000*p*b/min(c,2000/n)
      a=6*p*1e9/(n*r*1e12)
      limits=[math.ceil(k*t/a) for k in (4,9)]
      e=64e6*a/(64e6*a+t)
      assert (limits[0]<=64e6)==(e>=.8)
      w.writerow([p,r,c,n,codec,round(t,4),round(a*64e6,4),round(e,6),*limits])
      if r==100 and c==100 and (p==1 or n==16) and codec=='sparse50': print(p,n,t,a*64e6,e,*limits)
