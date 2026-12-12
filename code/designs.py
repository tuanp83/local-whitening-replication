import numpy as np, csv
from lib import *; from lw import *
def cz_sites():
    r=list(csv.reader(open('../data/Chetty_Data_contiguousUS.csv',encoding='utf-8-sig')))[1:]; ids={int(q[0]) for q in r}
    p=[list(map(float,q)) for q in csv.reader(open('../data/Chetty_Data_proj.csv'))]; P=np.array([q[2:4] for q in p if int(q[0]) in ids]); P=P-P.min(0); return P/P.max()
def K_h(S,H): r=np.sqrt((S**2).sum(1));D=dist(S);np.fill_diagonal(D,0);return .5*(r[:,None]**(2*H)+r[None]**(2*H)-D**(2*H))
def sites(name,rng):
    if name=="cz": S=cz_sites(); return S,W_knn(S,6)
    t,n=name.split(); n=int(n)
    if t=="lattice": m=int(round(n**.5)); return grid(m,2)[0],W_lattice(m,2,"rook")
    S=rng.uniform(size=(n,2)); return S,W_knn(S,6)
def laws(S):
    """Cholesky-type factors of the error laws on the unit square; last entry: LBM plus independent noise"""
    n=len(S); ch=lambda K:cholesky(K+1e-10*np.eye(n),lower=True); D=dist(S); np.fill_diagonal(D,0); area=1. if S[:,1].max()>.9 else S[:,1].max(); h=(area/n)**.5
    off=np.array([(a,b) for a in (-.75,.75) for b in (-.75,.75)])*h; P=(S[:,None]+off[None]).reshape(-1,2); Ks=-.5*dist(P).reshape(n,4,n,4).mean((1,3)); r0=np.sqrt(((P+1)**2).sum(1)).reshape(n,4).mean(1)
    L=ch(lbm_cov(S)); return {"LBM":L,"LBM, locally averaged":ch(Ks+.5*(r0[:,None]+r0[None])+1e-9),"LBM, anisotropic":ch(lbm_cov(S@np.diag([3.,1.]))),"Fractional, H=0.75":ch(K_h(S,.75)),"Local to unity, c=20":ch(np.exp(-20*D)),"LBM plus noise":(L,.1)}
def draw(F,R,rng):
    if isinstance(F,tuple): return F[0]@rng.normal(size=(len(F[0]),R))+F[1]*rng.normal(size=(len(F[0]),R))
    return F@rng.normal(size=(F.shape[1],R))
def confounder(S): return (3*np.sin(3*S[:,0])*np.cos(2*S[:,1]))[:,None]
