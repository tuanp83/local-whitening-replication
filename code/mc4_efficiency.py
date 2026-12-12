"""Standard deviation of local whitening relative to efficient GLS when u and x are LBM, no confounder: k=1..4 and the rule of order.py (applied to y and x).
pooled: one regression over all sites; blocks: average of the nine block estimates, the estimator of the paper. First line of every design: with no site dropped from GLS."""
from order import *; from designs import *
R=2000; rng=np.random.default_rng(404)
for site in ("cz","lattice 1024","uniform 1024","lattice 2025","uniform 2025","lattice 4096","uniform 4096"):
    S,W=sites(site,rng); n=len(S); L=cholesky(lbm_cov(S)+1e-10*np.eye(n),lower=True); x,u=draw(L,R,rng),draw(L,R,rng); Wx=W@x
    Li=lambda a:solve_triangular(L,a,lower=True); e=Li(np.ones(n)); p=lambda a:a-np.outer(e,e@a)/(e@e)
    s0=fit_scores(np.eye(n),p(Li(u)),[p(Li(x)),p(Li(Wx))])[0].std(); o=Order(S,B=4000 if n<3000 else 2000); P=[];B=[]
    for k in o.ks: P.append(fit_scores(o.T[k],u,[x,Wx])[0]); B.append(t_group(o.T[k],u,[x,Wx],o.g[k])[1].mean(0))
    kh=o.choose(u,x)-1; r=np.arange(R); P.append(np.array(P)[kh,r]); B.append(np.array(B)[kh,r])
    print(site,"| pooled k=1..4, rule",*(f"{v.std()/s0:.3f}" for v in P),"| blocks",*(f"{v.std()/s0:.3f}" for v in B),"| share of k",*(f"{np.mean(kh==j):.3f}" for j in range(4)),"| kept",*(o.kept[k] for k in o.ks),flush=True)
