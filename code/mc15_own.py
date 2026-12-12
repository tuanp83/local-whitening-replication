"""Regression on x alone: size, length and power of the block t test with k=2, 3, 4 and with the rule of order.py over {2,3,4} and {3,4}. Laws: those of designs.py and a unit root driven by an
exponential field with range .15; with and without the confounder. usage: mc15_own.py site R"""
import sys
from order import *; from designs import *; from mwfield import mwB; from scipy import stats
site,R=sys.argv[1],int(sys.argv[2]); rng=np.random.default_rng([1515,len(site),sum(map(ord,site))]); S,W=sites(site,rng); n=len(S); mu=confounder(S); cr=stats.t.ppf(.975,8); o=Order(S,ks=(2,3,4),B=2000); F=laws(S); K=mwB(S,.15); F["Unit root, B range .15"]=cholesky((K+K.T)/2+1e-11*np.eye(n),lower=True)
print("#",site,"n",n,"R",R,"\nlaw|conf|size k2|k3|k4|rule 234|rule 34|length k2|k3|k4|rule 234|rule 34|share k2|k3|k4",flush=True)
for nm,f in F.items():
    u0,x0=draw(f,R,rng),draw(f,R,rng)
    for cf in (0,1):
        x=x0+cf*mu; y=u0+cf*mu; t=[];l=[]
        for k in (2,3,4): a,B=t_group(o.T[k],y,[x],o.g[k]); t.append(a); l.append(2*cr*B.std(0,ddof=1)/3)
        k2,k3=o.choose(y,x),o.choose(y,x,kmin=3); ix=np.arange(R); t,l=np.array(t),np.array(l); T=np.vstack([t,t[k2-2,ix],t[k3-2,ix]]); Q=np.vstack([l,l[k2-2,ix],l[k3-2,ix]])
        print(f"{nm}|{cf}|"+"|".join(f"{v:.4f}" for v in [*np.mean(abs(T)>cr,1),*Q.mean(1),*[np.mean(k2==k) for k in (2,3,4)]]),flush=True)
