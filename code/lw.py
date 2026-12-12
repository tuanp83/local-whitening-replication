"""Local whitening: kriging residuals under the linear variogram from q nearest predecessors, with weights that annihilate
polynomials of degree <= order."""
import numpy as np, itertools
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
def local_whitener(S,q=12,order=1,Lam=8.,angle=.5773,rho=20.):
    """returns sparse T (kept rows x n) and indices of kept sites. Rows have unit LBM variance.
    Drops a site if sum|l|>Lam or if a predecessor is farther than rho in units of z=n^(1/d)s, s scaled to a longest side of one."""
    n,d=S.shape; unit=n**(1/d)/(S.max(0)-S.min(0)).max(); far=[]
    if d==2: key=S@np.array([np.cos(angle),np.sin(angle)])
    else: key=S@np.array([1.,.31,.137])[:d]
    o=np.argsort(key); P=S[o]; I=[];Jc=[];V=[];keep=[]; k0=min(n,8*q+20); tree=cKDTree(P); _,nb=tree.query(P,k=k0)
    pw=[a for a in itertools.product(range(order+1),repeat=d) if sum(a)<=order]; pw.sort(key=sum); p=len(pw)
    for i in range(q,n):
        c=nb[i][nb[i]<i][:q]
        if len(c)<q: c=np.argsort(((P[:i]-P[i])**2).sum(1))[:q]
        D=P[c]-P[i]; sc=np.sqrt((D**2).sum(1)).max(); D=D/sc; far.append(sc*unit)
        if sc*unit>rho: continue
        G=-np.sqrt(((D[:,None]-D[None])**2).sum(-1))/2; g=-np.sqrt((D**2).sum(1))/2
        F=np.column_stack([np.prod(D**np.array(a),axis=1) for a in pw]); f=np.zeros(p); f[0]=1
        M=np.block([[G,F],[F.T,np.zeros((p,p))]])
        try: lam=np.linalg.solve(M,np.r_[g,f])[:q]
        except np.linalg.LinAlgError: continue
        if np.abs(lam).sum()>Lam: continue
        v=(lam@G@lam-2*lam@g)*sc
        if not v>0: continue
        a=1/np.sqrt(v); r=len(keep); keep.append(o[i]); I+= [r]*(q+1); Jc+=[o[i]]+list(o[c]); V+=[a]+list(-a*lam)
    local_whitener.log.append((n,d,q,order,max(far),sum(f>rho for f in far)))
    return csr_matrix((V,(I,Jc)),shape=(len(keep),n)),np.array(keep)
local_whitener.log=[]
def fit_scores(T,Y,Xs):
    """batch OLS of TY on TX (no intercept), target = last regressor. returns b, v (partialled regressor), e residuals"""
    y=T@Y; Z=[T@x for x in Xs]; t=Z[-1]; O=Z[:-1]
    if O:
        A=np.stack(O); Q=np.einsum('anr,bnr->rab',A,A); Qi=np.linalg.inv(Q)
        pr=lambda v:v-np.einsum('anr,ra->nr',A,np.einsum('rab,rb->ra',Qi,np.einsum('anr,nr->ra',A,v)))
    else: pr=lambda v:v
    v=pr(t); yy=pr(y); vv=(v**2).sum(0); b=(v*yy).sum(0)/vv; return b,v,yy-b*v
def t_hac(b,v,e,Sk,bw):
    K=np.prod(np.maximum(1-np.abs(Sk[:,None]-Sk[None])/bw,0),axis=2); z=v*e; return b*(v**2).sum(0)/np.sqrt((z*(K@z)).sum(0))
def blocks(S,k):
    """k x k blocks with equal numbers of sites"""
    r=np.argsort(np.argsort(S[:,0])); a=(r*k)//len(S); g=np.zeros(len(S),int)
    for j in range(k):
        I=np.where(a==j)[0]; rr=np.argsort(np.argsort(S[I,1])); g[I]=j*k+(rr*k)//len(I)
    return g
def t_group(T,Y,Xs,g):
    G=g.max()+1; B=np.array([fit_scores(T[np.where(g==j)[0]],Y,Xs)[0] for j in range(G)]); return B.mean(0)/(B.std(0,ddof=1)/np.sqrt(G)),B
