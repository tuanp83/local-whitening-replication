"""Further designs: (A) spatial unit roots driven by an exponential field B with a fixed range on the map (exponent H=2 in the plane), (B) regressor and error with different exponents,
(C) non-Gaussian linear errors, (D) the six laws of designs.py with the randomization (sign-change) test of Canay-Romano-Shaikh 2017 on the nine block estimates.
All with and without the confounder of designs.py; k=1..4 and the rule of order.py (k=2,3,4). usage: mc11_designs.py site R"""
import sys
from order import *; from designs import *; from scipy import stats; from scipy.special import ellipe
site,R=sys.argv[1],int(sys.argv[2]); rng=np.random.default_rng([1111,len(site),sum(map(ord,site))]); S,W=sites(site,rng); n=len(S); mu=confounder(S); cr=stats.t.ppf(.975,8); o=Order(S,B=2000)
def mwB(S,phi):
    """covariance, pinned at the origin, of the unit root field driven by B with covariance exp(-|v|/phi): variogram E|r-V|-E|V|, V with density proportional to exp(-|v|/phi)"""
    z,w=np.polynomial.legendre.leggauss(120); z=(z+1)/2; w=w/2; rr=np.linspace(0,2.,4001); M=lambda r,v:(2/np.pi)*(r+v)*ellipe(np.minimum(4*r*v/np.maximum(r+v,1e-300)**2,1))*v*np.exp(-v/phi)/phi**2
    q=lambda r,e:np.sum(w*4*z**3*M(r,r+e*z**4)*abs(e))                                       # graded at the kink v=r
    G=np.array([2*phi if r==0 else q(r,-r)+sum(np.sum(w*M(r,np.maximum(r+c+(d-c)*z,0))*(d-c)) for c,d in ((phi,4*phi),(4*phi,12*phi),(12*phi,45*phi)))+q(r,phi) for r in rr]); G-=2*phi
    from scipy.interpolate import CubicSpline; g=CubicSpline(rr,G); D=dist(S); np.fill_diagonal(D,0); r=np.sqrt((S**2).sum(1)); return .5*(g(r)[:,None]+g(r)[None]-g(D))
ch=lambda K,e=1e-11:cholesky((K+K.T)/2+e*np.eye(n),lower=True)
L=laws(S); H=lambda h:ch(K_h(S,h)); nor=lambda F:draw(F,R,rng); exp_=lambda F:F@(rng.exponential(size=(n,R))-1); t5=lambda F:F@(rng.standard_t(5,size=(n,R))*np.sqrt(.6))
B15,B05=ch(mwB(S,.15)),ch(mwB(S,.05)); h={a:H(a) for a in (.25,.75)}; h[.5]=L["LBM"]
J=[("A: unit root, B with range .15",lambda:(nor(B15),nor(B15))),("A: unit root, B with range .05",lambda:(nor(B05),nor(B05)))]
for a,b in ((.75,.5),(.5,.75),(.75,.25),(.25,.75)): J.append((f"B: Hx={a}, Hu={b}",lambda a=a,b=b:(nor(h[a]),nor(h[b]))))
J+=[("C: exponential innovations",lambda:(exp_(h[.5]),exp_(h[.5]))),("C: t5 innovations",lambda:(t5(h[.5]),t5(h[.5])))]+[("D: "+k,lambda F=F:(nor(F),nor(F))) for k,F in L.items()]
SG=np.array(list(itertools.product((1,-1),repeat=8))); SG=np.column_stack([np.ones(256),SG])
def crs(B):
    """sign changes of the block estimates: rejects if at most 5 per cent of the 256 statistics are at least as large (no randomization at ties)"""
    a=abs(B.mean(0))-1e-12; return np.mean((abs(SG@B/9)>=a).mean(0)<=.05)
print("#",site,"n",n,"R",R,"\ndesign|conf|size k1|k2|k3|k4|rule|CRS k2|power .25 k2|rule|CRS k2|length k1|k2|k3|k4|rule|bias/sd k2|k3|share k2|k3|k4",flush=True)
for nm,f in J:
    x0,u0=f()
    for cf in (0,1):
        x=x0+cf*mu; Wx=W@x; y=u0+cf*mu; y1=y+.25*Wx; t={};tp={};ln={};bs={}; c=cp=0
        for k in o.ks:
            t[k],B=t_group(o.T[k],y,[x,Wx],o.g[k]); tp[k],B1=t_group(o.T[k],y1,[x,Wx],o.g[k]); ln[k]=2*cr*B.std(0,ddof=1)/3; bs[k]=B.mean(0).mean()/B.mean(0).std()
            if k==2: c,cp=crs(B),crs(B1)
        k0,k1=o.choose(y,x),o.choose(y1,x); pick=lambda v,kh:np.array([v[k] for k in o.ks])[kh-1,np.arange(R)]; rj=lambda v:np.mean(abs(v)>cr)
        print(f"{nm}|{cf}|"+"|".join(f"{z:.4f}" for z in [rj(t[k]) for k in o.ks]+[rj(pick(t,k0)),c,rj(tp[2]),rj(pick(tp,k1)),cp]+[ln[k].mean() for k in o.ks]+[pick(ln,k0).mean(),bs[2],bs[3]]+[np.mean(k0==k) for k in (2,3,4)]),flush=True)
