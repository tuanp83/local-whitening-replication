"""First differences on a planar lattice with independent LBM: variance of the naive t statistic against (3 pi/32) ln n;
d=1 and d=3 checks of the rule k>=d/2"""
import numpy as np
from designs import *
from scipy import stats
rng=np.random.default_rng(78); R=1000
for m in (16,32,64,90):
    S=grid(m,2)[0]; n=m*m; L=cholesky(lbm_cov(S)+1e-10*np.eye(n),lower=True); d=lambda Z:(Z[m:]-Z[:-m]); x,u=d(draw(L,R,rng)),d(draw(L,R,rng)); b=(x*u).sum(0)/(x*x).sum(0); e=u-b*x; t=b/np.sqrt((e*e).mean(0)/(x*x).sum(0))
    J=np.arange(-m+1,m); a,c=np.meshgrid(J,J,indexing='ij'); r=lambda a,c:np.hypot(a,c); rho=.5*(r(a+1,c)+r(a-1,c)-2*r(a,c)); fej=np.clip(1-abs(a)/(m-1),0,None)*(1-abs(c)/m)
    print(f"FD n={n} var(t) {t.var():.3f} exact sum {(rho**2*fej).sum():.3f} (3pi/32)ln n {3*np.pi/32*np.log(n):.3f} rej {np.mean(abs(t)>1.96):.3f}",flush=True)
for d,m,ks in ((1,1000,((0,4),(1,6),(2,8))),(3,12,((0,16),(1,16),(2,40)))):
    S=grid(m,d)[0]; n=len(S); W=W_lattice(m,d,"nn1" if d==1 else "six"); mu=3*np.sin(3*S[:,:1])*(1 if d==1 else np.cos(2*S[:,1:2]))
    off=np.array(list(itertools.product((-.75,.75),repeat=d)))/m; P=(S[:,None]+off[None]).reshape(-1,d); c=len(off); Ks=-.5*dist(P).reshape(n,c,n,c).mean((1,3)); r0=np.sqrt(((P+1)**2).sum(1)).reshape(n,c).mean(1)
    for nm,K in (("LBM",lbm_cov(S)),("averaged",Ks+.5*(r0[:,None]+r0[None])+1e-9),("H=.75",K_h(S,.75))):
        F=cholesky(K+1e-9*np.eye(n),lower=True)
        for cf in (0,1):
            u=draw(F,R,rng)+cf*mu; x=draw(F,R,rng)+cf*mu; o=[]
            for k,q in ks:
                T,a=local_whitener(S,q,k,16.); g=(np.argsort(np.argsort(S[a,0]))*8)//len(a) if d==1 else blocks(S[a],3); G=g.max()+1; t,_=t_group(T,u,[x,W@x],g); o.append(round(float(np.mean(abs(t)>stats.t.ppf(.975,G-1))),3))
            print(f"d={d} n={n} {nm} conf={cf} group t size k=0,1,2: {o}",flush=True)
