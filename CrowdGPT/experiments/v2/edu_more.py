from edu_lag import run

for seed in range(2):
    for opt in ['muon','adamw']:
        for mode,k in [('cut',0),('decay',8),('decay',4)]:
            run(seed,opt,16,mode,k)
