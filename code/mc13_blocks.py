"""Number of blocks (9, 16, 25) and order k=2 and 3, for the six laws of designs.py and a unit root driven by an exponential field with range .15.
usage: mc13_blocks.py site R [own]; with own, x is the only regressor and the hypothesis is on its coefficient"""
import sys
from designs import *; from mwfield import mwB; from scipy import stats
site,R=sys.argv[1],int(sys.argv[2]); own=len(sys.argv)>3; rng=np.random.default_rng([1313,len(site),sum(map(ord,site))]); S,W=sites(site,rng); n=len(S); mu=confounder(S); F=laws(S); K=mwB(S,.15); F["Unit root, B range .15"]=cholesky((K+K.T)/2+1e-11*np.eye(n),lower=True)
TT={k:local_whitener(S,q,k,16.) for k,q in ((2,20),(3,30))}; J=[(k,G) for k in (2,3) for G in (3,4,5)]
print("#",site,"n",n,"methods",[f"k={k} G={G*G}" for k,G in J],"\nlaw|conf|size (6)|length (6)|power .25 (6)|sd k=2 G=9, 16, 25",flush=True)
for nm,f in F.items():
    u0,x0=draw(f,R,rng),draw(f,R,rng)
    for cf in (0,1):
        x=x0+cf*mu; Wx=W@x; y=u0+cf*mu; s=[];l=[];p=[];sd=[]
        for k,G in J:
            T,a=TT[k]; cr=stats.t.ppf(.975,G*G-1); t,B=t_group(T,y,[x] if own else [x,Wx],blocks(S[a],G)); se=B.std(0,ddof=1)/G; b=B.mean(0); s.append(np.mean(abs(b)>cr*se)); l.append(np.mean(2*cr*se)); p.append(np.mean(abs(b+.25)>cr*se)); sd.append(b.std())
        print(f"{nm}|{cf}|"+"|".join(f"{v:.4f}" for v in s+l+p+sd[:3]),flush=True)
