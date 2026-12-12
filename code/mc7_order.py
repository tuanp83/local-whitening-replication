"""Order of the filter and frequency of the confounder: ax*f added to x and ay*f to u. f = sin(w s1)cos(2 w s2/3), a Gaussian hill of radius r, or a ridge tanh(u/h) across the map. Size at theta=0, power at theta=.25,
mean length; for k=1..4, for the rule of order.py (kmin=2) applied to y and x and to x alone, and for the rule with kmin=1. usage: mc7_order.py site R"""
import sys
from order import *; from designs import *; from scipy import stats
site,R=sys.argv[1],int(sys.argv[2]); rng=np.random.default_rng([7707,len(site)]); S,W=sites(site,rng); n=len(S); cr=stats.t.ppf(.975,8); o=Order(S)
print("#",site,"n",n,"kept",o.kept,"largest distance",{l[3]:round(float(l[4]),1) for l in local_whitener.log},flush=True)
print("site|law|shape|ax|ay|size k1|k2|k3|k4|rule|rule x only|rule kmin=1|length k1|k2|k3|k4|rule|power k1|k2|k3|k4|rule|share k1|k2|k3|k4",flush=True)
c=S.max(0)*np.array([.4,.35]); D=[("none",0*S[:,:1])]+[(f"w={w}",np.sin(w*S[:,:1])*np.cos(2*w/3*S[:,1:2])) for w in (3,6,9,12)]+[(f"r={r}",np.exp(-((S-c)**2).sum(1)/(2*r*r))[:,None]) for r in (.2,.1)]+[(f"h={h}",np.tanh((.8*(S[:,:1]-c[0])+.6*(S[:,1:2]-c[1]))/h)) for h in (.2,.1)]
for nm,F in laws(S).items():
    x0,u0=draw(F,R,rng),draw(F,R,rng)
    for sh,f in D:
        for ax,ay in (((0,0),) if sh=="none" else ((3,3),(1,9),(9,1))):
            x=x0+ax*f; Wx=W@x; y=u0+ay*f; t={};ln={};tp={}; y1=y+.25*Wx
            for k in o.ks: t[k],B=t_group(o.T[k],y,[x,Wx],o.g[k]); ln[k]=2*cr*B.std(0,ddof=1)/3; tp[k],_=t_group(o.T[k],y1,[x,Wx],o.g[k])
            k0,kx,k1,km=o.choose(y,x),o.choose(x),o.choose(y1,x),o.choose(y,x,kmin=1); pick=lambda v,kh:np.array([v[k] for k in o.ks])[kh-1,np.arange(R)]; rj=lambda v:np.mean(abs(v)>cr)
            v=[rj(t[k]) for k in o.ks]+[rj(pick(t,k0)),rj(pick(t,kx)),rj(pick(t,km))]+[ln[k].mean() for k in o.ks]+[pick(ln,k0).mean()]+[rj(tp[k]) for k in o.ks]+[rj(pick(tp,k1))]+[np.mean(k0==k) for k in o.ks]
            print(f"{site}|{nm}|{sh}|{ax}|{ay}|"+"|".join(f"{z:.4f}" for z in v),flush=True)
