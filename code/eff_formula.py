"""Asymptotic standard deviation of the pooled local whitening estimator relative to GLS, regression on x alone, x and u independent LBM:
{n sum_ij Omega_ij^2}^{1/2}/sum_i Omega_ii with Omega=TKT'. Orders k and numbers of predecessors q. Also a check by simulation (R draws)."""
from order import *; from designs import *
rng=np.random.default_rng(505); R=1000
print("sites|k|q|share kept|formula|formula per kept site|simulated")
for site in ("cz","lattice 1024","uniform 1024","lattice 4096"):
    S,W=sites(site,rng); n=len(S); K=lbm_cov(S); L=cholesky(K+1e-10*np.eye(n),lower=True); x,u=draw(L,R,rng),draw(L,R,rng)
    for k,qs in ((1,(6,12,20,30)),(2,(10,12,20,30,42)),(3,(16,20,30,42,60)),(4,(24,30,42,60))):
        for q in qs:
            T,a=local_whitener(S,q,k,16.); O=np.asarray(T@(T@K).T); m=len(a); tr=np.trace(O); F=(O**2).sum(); b=fit_scores(T,u,[x])[0]
            print(f"{site}|{k}|{q}|{m/n:.3f}|{np.sqrt(n*F)/tr:.3f}|{np.sqrt(m*F)/tr:.3f}|{b.std()*np.sqrt(n-1):.3f}",flush=True)
