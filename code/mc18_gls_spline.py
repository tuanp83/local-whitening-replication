"""GLS (LBM) with tensor-product cubic B-splines in the two coordinates among the regressors and the C-SCPC t test, in the designs of Table 4 (mc6_gls_poly.py, mc7_order.py):
waves 3 sin(w s1) cos(2w s2/3), hills and ridges, added to x and u, for LBM, locally averaged LBM and the fractional field with H=0.75. B-splines with K=6 and K=10 functions per
coordinate (equally spaced knots on the range of each coordinate), one tensor product dropped so that the constant is not in their span. Size and mean length of nominal 5 per cent tests of theta=0.
usage: mc18_gls_spline.py site R"""
import sys
from order import *; from designs import *; from cscpc import *; from mc6_gls_poly import batch
from scipy.interpolate import BSpline
def bspl(v,K):
    t=np.r_[[0.]*3,np.linspace(0,1,K-2),[1.]*3]; return BSpline.design_matrix(np.clip(v,0,1),t,3).toarray()
def tensor(S,K):
    u=(S-S.min(0))/(S.max(0)-S.min(0)); A,B=bspl(u[:,0],K),bspl(u[:,1],K); return (A[:,:,None]*B[:,None,:]).reshape(len(S),-1)[:,:-1]
site,R=sys.argv[1],int(sys.argv[2]); rng=np.random.default_rng([1818,len(site)]); S,W=sites(site,rng); n=len(S); D=dist(S); np.fill_diagonal(D,0); D=D/D.max(); C=CSCPC(D); H=lbm_gls(D)
HP={K:H@tensor(S,K) for K in (6,10)}; F=laws(S); c=S.max(0)*np.array([.4,.35])
print("#",site,"n",n,"q",C.q,"columns",{K:v.shape[1] for K,v in HP.items()},"\nlaw|confounder|size K=6|length|size K=10|length",flush=True)
for nm in ("LBM","LBM, locally averaged","Fractional, H=0.75"):
    x0,u0=draw(F[nm],R,rng),draw(F[nm],R,rng)
    for w in (0,3,6,9,12,"r=0.2","r=0.1","h=0.2","h=0.1"):
        if isinstance(w,str): e=float(w[2:]); m=3*(np.exp(-((S-c)**2).sum(1)/(2*e*e))[:,None] if w[0]=="r" else np.tanh((.8*(S[:,:1]-c[0])+.6*(S[:,1:2]-c[1]))/e))
        else: m=3*np.sin(w*S[:,:1])*np.cos(2*w/3*S[:,1:2])
        x,y=x0+m,u0+m; o=[]
        for K in HP: b,se,cv=batch(C,H@y,[H@x,H@(W@x)],HP[K]); o+=[np.mean(abs(b)>cv*se),np.mean(2*cv*se)]
        print(f"{nm}|{w}|"+"|".join(f"{v:.3f}" for v in o),flush=True)
