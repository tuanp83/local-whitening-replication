"""Bias/sd and n^{1/2} sd of the pooled estimator of theta as n grows; lattice, with confounder. R=1000"""
import numpy as np
from designs import *
rng=np.random.default_rng(77); R=1000
for nm in ("LBM","Fractional, H=0.75"):
    for m in (16,32,64,90):
        S,W=sites(f"lattice {m*m}",rng); n=m*m; F=cholesky((lbm_cov(S) if nm=="LBM" else K_h(S,.75))+1e-10*np.eye(n),lower=True); mu=confounder(S); u=draw(F,R,rng)+mu; x=draw(F,R,rng)+mu; o=[]
        L=cholesky(lbm_cov(S)+1e-10*np.eye(n),lower=True); Li=lambda a:solve_triangular(L,a,lower=True); e=Li(np.ones(n)); p=lambda a:a-np.outer(e,e@a)/(e@e); b,_,_=fit_scores(np.eye(n),p(Li(u)),[p(Li(x)),p(Li(W@x))]); o+=[b.mean()/b.std(),b.std()*m]
        for k,q in ((0,12),(1,12),(2,20)): b,_,_=fit_scores(local_whitener(S,q,k,16.)[0],u,[x,W@x]); o+=[b.mean()/b.std(),b.std()*m]
        print(f"{nm}|{n}|"+"|".join(f"{v:.3f}" for v in o),flush=True)
