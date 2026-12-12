"""Planar lattice, one regressor, no confounder, filter with k=0 and q=12: rejection rate of the block t test, variance of the conventional t statistic, and mean correlation of the estimates of adjacent blocks,
for fractional x and u with exponent H. The condition 2(2-2H)>=2 for k=0 is H<=1/2. usage: mc12_regimes.py"""
from designs import *; from scipy import stats
cr=stats.t.ppf(.975,8)
print("H|n|R|rej block t|rej conventional t|var conventional t|mean corr adjacent blocks|mean corr all blocks",flush=True)
for m,R in ((16,20000),(32,10000),(64,4000)):
    S,_=grid(m,2); n=m*m; rng=np.random.default_rng([1212,m]); T,a=local_whitener(S,12,0,16.); g=blocks(S[a],3); adj=np.array([[abs(i//3-j//3)+abs(i%3-j%3)==1 for j in range(9)] for i in range(9)])
    for H in (.25,.4,.5,.6,.75,.9):
        F=cholesky(K_h(S,H)+1e-10*np.eye(n),lower=True); x,u=[T@(F@rng.normal(size=(n,R))) for _ in (0,1)]
        B=np.array([(x[g==j]*u[g==j]).sum(0)/(x[g==j]**2).sum(0) for j in range(9)]); t=3*B.mean(0)/B.std(0,ddof=1); b=(x*u).sum(0)/(x**2).sum(0); tc=b*np.sqrt((x**2).sum(0))/(u-b*x).std(0); C=np.corrcoef(B)
        print(f"{H}|{n}|{R}|{np.mean(abs(t)>cr):.4f}|{np.mean(abs(tc)>1.96):.4f}|{tc.var():.3f}|{C[adj].mean():.4f}|{C[~np.eye(9,dtype=bool)].mean():.4f}",flush=True)
