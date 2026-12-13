from edu_lag import run
for seed in range(2):
    for opt in ['muon','adamw']:
        for alloc in [[6,5,5],[12,3,1]]:
            run(seed,opt,16,'decay',0,alloc)
