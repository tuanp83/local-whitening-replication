"""Relative systematic bias of the pooled estimator of the neighbour coefficient in the regression on (x,Wx) when x and u share a smooth function that does not depend on their
stochastic parts, from the expected moments. Square lattice, four nearest neighbours, k=1, q=12. all: every site of I_n; interior: only sites for which no predecessor, nor the site
itself, has a neighbourhood in W that is cut by the boundary, so that TW annihilates polynomials of degree one (condition (ii) of Proposition 1 with p=k)."""
from lib import *; from lw import *; from designs import K_h,sites
print("H|n|sites|n kept|bias/sd of theta|log slope in n|predicted")
for H in (.5,.75):
    pr={}
    for m in (16,32,64,90):
        S,W=sites(f"lattice {m*m}",None); n=m*m; T,a=local_whitener(S,12,1,16.); K=K_h(S,H); f=3*np.sin(3*S[:,0])*np.cos(2*S[:,1]); T=T.toarray(); W=np.asarray(W.todense()) if hasattr(W,'todense') else W
        e=1/m; inn=(S.min(1)>e)&(S.max(1)<1-e); ok=~((T!=0)&~inn[None]).any(1)
        for nm,sel in (("all",np.ones(len(T),bool)),("interior",ok)):
            A=T[sel]; B=[A,A@W]; O=A@K@A.T; Cx=[[B[i]@K@B[j].T for j in (0,1)] for i in (0,1)]; mu=[b@f for b in B]; mf=A@f
            Q=np.array([[np.trace(Cx[i][j])+mu[i]@mu[j] for j in (0,1)] for i in (0,1)]); V=np.array([[(Cx[i][j]*O).sum()+mu[i]@O@mu[j] for j in (0,1)] for i in (0,1)]); g=np.linalg.solve(Q,np.array([mu[0]@mf,mu[1]@mf])); Vb=np.linalg.solve(Q,np.linalg.solve(Q,V).T); r=abs(g[1])/Vb[1,1]**.5
            p=pr.get(nm); print(f"{H}|{n}|{nm}|{sel.sum()}|{r:.3f}|{'' if p is None else format(np.log(r/p[1])/np.log(n/p[0]),'.2f')}|{.5-(4-2*H)/2:.2f}",flush=True); pr[nm]=(n,r)
