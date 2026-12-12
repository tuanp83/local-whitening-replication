"""Choice of the order k (Section 4.3 of the paper). T_k y and T_k x are projected on filtered global polynomials of degree k+1 to P, P=6,8,10. The statistic is the
sum of squares of the projection relative to the sum of squares of the filtered variable over a subset J of about n^(2/3) sites (all sites if full=True). Its critical value is the 95 per cent
quantile when the variable is Levy-Brownian motion at the same sites. k-hat is the smallest order, starting from kmin=2, at which all statistics are below their critical values, else the largest."""
import numpy as np
from lib import *; from lw import *
QK={1:12,2:20,3:30,4:42}
def legendre(S,P,lo=1):
    u=2*(S-S.min(0))/(S.max(0)-S.min(0))-1; B=np.polynomial.legendre.Legendre.basis
    return np.column_stack([B(a)(u[:,0])*B(b)(u[:,1]) for d in range(lo,P+1) for a in range(d+1) for b in (d-a,)])
class Order:
    def __init__(s,S,ks=(1,2,3,4),PP=(6,8,10),level=.05,Lam=16.,B=4000,G=3,seed=5,angle=.5773,full=False):
        s.ks=ks; s.PP=PP; n=len(S); z=cholesky(lbm_cov(S+1)+1e-10*np.eye(n),lower=True)@np.random.default_rng(seed).normal(size=(n,B)); s.T={};s.g={};s.Q={};s.cv={};s.kept={};s.J={};s.m={}
        for k in ks:
            T,a=local_whitener(S,QK[k],k,Lam,angle); s.T[k]=T; s.kept[k]=len(a); s.g[k]=blocks(S[a],G); s.J[k]=np.arange(len(a)) if full else np.arange(0,len(a),int(np.ceil(n**(1/3))))
            s.Q[k]=np.linalg.qr(T@legendre(S,max(PP),k+1))[0]; s.m[k]=[(P+1)*(P+2)//2-(k+1)*(k+2)//2 for P in PP]; s.cv[k]=np.quantile(s.stat(k,z),1-level,axis=1)
    def stat(s,k,x):
        v=s.T[k]@x; e=np.cumsum((s.Q[k].T@v)**2,0); return e[np.array(s.m[k])-1]/(v[s.J[k]]**2).sum(0)
    def choose(s,*X,kmin=2):
        """X: arrays n x R (outcome and underlying regressors); returns the order for every column, kmin<=k<=max(ks)"""
        out=np.full(X[0].shape[1],s.ks[-1])
        for k in [k for k in s.ks[::-1] if k>=kmin]: out[np.all([(s.stat(k,x)<=s.cv[k][:,None]).all(0) for x in X],0)]=k
        return out
