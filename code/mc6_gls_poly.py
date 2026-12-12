"""GLS (LBM) with Legendre polynomials of degree p in the coordinates and the C-SCPC t test, confounder 3 sin(w s1) cos(2w s2/3). Size and mean length.
The C-SCPC critical values are computed for all replications together. With a third argument: the hills and ridges of mc7_order.py. usage: mc6_gls_poly.py site R [other]"""
import sys
from order import *; from designs import *; from cscpc import *
def batch(C,Hy,HX,HP):
    """Hy n x R; HX list of n x R regressors, target last; HP n x m common regressors. returns b, se, cv"""
    n,R=Hy.shape; Q=np.linalg.qr(HP)[0] if HP is not None and HP.shape[1] else None; pr=(lambda a:a-Q@(Q.T@a)) if Q is not None else (lambda a:a)
    y,o,w=pr(Hy),pr(HX[0]),pr(HX[1]); c=(o*w).sum(0)/(o*o).sum(0); v=w-c*o; vv=(v*v).sum(0); b=(v*y).sum(0)/vv; u=y-b*v-o*((o*y).sum(0)/(o*o).sum(0)); e=n*u*v/vv; e=e-e.mean(0); q=C.q
    se=np.sqrt(((C.r.T@e)**2).sum(0)/q)/np.sqrt(n); x=v; sg=np.where(x>=0,1.,-1.); We=np.empty((q+1,n,R)); We[0]=np.abs(x)/np.sqrt(n)
    for j in range(q):
        t=x*C.r[:,j:j+1]; t=pr(t); t=t-o*((o*t).sum(0)/(o*o).sum(0)); t=t-v*((v*t).sum(0)/vv); We[j+1]=sg*t
    Om=np.empty((len(C.Sg),R,q+1,q+1))
    for i,A in enumerate(C.Sg):
        AW=(A@We.transpose(1,0,2).reshape(n,-1)).reshape(n,q+1,R); Om[i]=np.einsum('anr,nbr->rab',We,AW)
    return b,se,np.array([max(C.cv,findcv(Om[:,r],C.al,q)) for r in range(R)])
if __name__=="__main__":
    site,R=sys.argv[1],int(sys.argv[2]); rng=np.random.default_rng([606,len(site)]); S,W=sites(site,rng); n=len(S); D=dist(S); np.fill_diagonal(D,0); D=D/D.max(); C=CSCPC(D); H=lbm_gls(D); HP={p:(H@legendre(S,p) if p else None) for p in (0,3,5,8)}
    # check of the batch code against cscpc.py
    F=laws(S); a,b_=draw(F["LBM"],2,rng),draw(F["LBM"],2,rng); z=batch(C,H@a,[H@b_,H@(W@b_)],HP[5]); s=C(H@a[:,0],np.column_stack([(H@b_)[:,0],(H@(W@b_))[:,0],HP[5]]),1); print("# check",[float(abs(z[i][0]-s[i])) for i in range(3)],"n",n,"q",C.q,flush=True)
    for nm in ("LBM","LBM, locally averaged","Fractional, H=0.75"):
        x0,u0=draw(F[nm],R,rng),draw(F[nm],R,rng)
        c=S.max(0)*np.array([.4,.35]); other=len(sys.argv)>3
        for w in ((0,3,6,9,12) if not other else ("r=0.2","r=0.1","h=0.2","h=0.1")):
            if other: e=float(w[2:]); m=3*(np.exp(-((S-c)**2).sum(1)/(2*e*e))[:,None] if w[0]=="r" else np.tanh((.8*(S[:,:1]-c[0])+.6*(S[:,1:2]-c[1]))/e))
            else: m=3*np.sin(w*S[:,:1])*np.cos(2*w/3*S[:,1:2])
            x,y=x0+m,u0+m; o=[]
            for p in HP: b,se,cv=batch(C,H@y,[H@x,H@(W@x)],HP[p]); o+=[np.mean(abs(b)>cv*se),np.mean(2*cv*se)]
            print(f"{site}|{nm}|{w}|"+"|".join(f"{v:.3f}" for v in o),flush=True)
