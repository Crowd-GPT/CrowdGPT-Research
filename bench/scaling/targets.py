import csv,math
with open('targets.csv','w') as f:
 w=csv.writer(f)
 w.writerow(['params_B','nodes','worker_TFLOPS','client_Mbps','80_tokens','90_tokens','95_tokens'])
 for p in (1,3,7,32):
    for n in (1,2,4,8,16,20,32,64,128):
        for rate in (25,50,100,200):
            for link in (10,100,1000):
                T=.020+8*p*1e9*(1117272/1317632)/(1e6*min(link,2000/n))
                vals=[math.ceil(k*T*n*rate*1e12/(6*p*1e9)) for k in (4,9,19)]
                w.writerow([p,n,rate,link,*vals])
                if rate==link==100 and p in (1,32): print(p,n,*[round(v/1e6,2) for v in vals])
