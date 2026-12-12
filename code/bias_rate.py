"""Relative bias of the pooled estimator in the regression on x alone when x and u share a smooth function m that does not depend on their stochastic parts (Proposition 3).
bias/sd ~ |Tm|^2/{sum_ij Omega_ij^2 + 2 (Tm)'Omega(Tm)}^{1/2}; predicted order lambda^{(d-4(k+1)+2Hx+2Hu)/2}. Lattices in two and three dimensions."""
from lib import *; from lw import *; from designs import K_h
import itertools
def lat(m,d): return np.array(list(itertools.product(np.arange(m)/m,repeat=d)))+.5/m
print("d|H|k|m|n|bias/sd|log slope in m|predicted")
for d,ms,QQ in ((2,(16,32,64,90),{0:12,1:12,2:20}),(3,(10,12,16,20),{1:16,2:40})):
    for H in (.5,.75):
        for k,q in QQ.items():
            pr=None
            for m in ms:
                S=lat(m,d); n=m**d; T,a=local_whitener(S,q,k,16.); K=K_h(S,H); O=np.asarray(T@(T@K).T); f=T@(3*np.sin(3*S[:,0])*np.cos(2*S[:,1])); b=(f@f)/np.sqrt((O**2).sum()+2*f@O@f)
                print(f"{d}|{H}|{k}|{m}|{n}|{b:.4f}|{'' if pr is None else format(np.log(b/pr[1])/np.log(m/pr[0]),'.2f')}|{(d-4*(k+1)+4*H)/2:.2f}",flush=True); pr=(m,b)
