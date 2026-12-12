"""Variance of the conventional t statistic in first differences: more replications, and the variance of the standardized score."""
from designs import *
rng=np.random.default_rng(79); print("n|R|var t|var of score/(n^.5 sd sd)|exact sum|(3pi/32) ln n|rejection")
for m,R in ((16,40000),(32,20000),(64,8000),(90,4000)):
    S=grid(m,2)[0]; n=m*m; L=cholesky(lbm_cov(S)+1e-10*np.eye(n),lower=True); V=[];Z=[]; J=np.arange(-m+1,m); a,c=np.meshgrid(J,J,indexing='ij'); q=np.hypot; rho=.5*(q(a+1,c)+q(a-1,c)-2*q(a,c)); fe=np.clip(1-abs(a)/(m-1),0,None)*(1-abs(c)/m); N=m*(m-1)
    for _ in range(R//1000):
        d=lambda Z:(Z[m:]-Z[:-m])*m**.5; x,u=d(draw(L,1000,rng)),d(draw(L,1000,rng)); s=(x*u).sum(0); b=s/(x*x).sum(0); e=u-b*x; V.append(b/np.sqrt((e*e).mean(0)/(x*x).sum(0))); Z.append(s/N**.5)
    t=np.concatenate(V); s=np.concatenate(Z); print(f"{n}|{R}|{t.var():.3f}|{s.var():.3f}|{(rho**2*fe).sum():.3f}|{3*np.pi/32*np.log(n):.3f}|{np.mean(abs(t)>1.96):.4f}",flush=True)
