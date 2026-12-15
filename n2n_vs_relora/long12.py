import pilot12 as p
stages=40
p.train=p.data('train',stages*p.N*p.B).reshape(stages*p.N,p.B,p.T+1)
p.val=p.data('val',512)
modes=['continuous','fixed','rotate','relora']
for seed in [17,42]:
    for mode in (modes if seed==17 else reversed(modes)):
        p.run(mode,seed,stages,f'long12-{seed}')
