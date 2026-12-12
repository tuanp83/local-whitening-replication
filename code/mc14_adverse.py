"""Confounders constructed against the test as in the proof of Theorem 2(b), on square lattices. x is Levy-Brownian motion, u is Levy-Brownian motion (H=1/2) or a unit root driven by an
exponential field with range .15 on the map (H=2). For the filter of order k the function m has derivatives of order k+1 that are bounded by f times those of 3 sin(3 s1) cos(2 s2).
m interpolates, by a trigonometric polynomial of frequency at most a fraction c of the Nyquist frequency, the block weights of the estimator scaled to the same bias in every block; c is the value in
{1,.7,.5,.35} with the largest average bias. Derivatives are computed on a grid four times finer. usage: mc14_adverse.py m R"""
import sys
from designs import *; from mwfield import mwB; from scipy import stats
m,R=int(sys.argv[1]),int(sys.argv[2]); n=m*m; rng=np.random.default_rng([1414,m]); S,W=sites(f"lattice {n}",rng); cr=stats.t.ppf(.975,8); ch=lambda K:cholesky((K+K.T)/2+1e-11*np.eye(n),lower=True)
g=(np.arange(400)+.5)/400; A,Bq=np.meshgrid(g,g,indexing="ij"); tr=lambda j,w,v:w**j*np.sin(w*v+j*np.pi/2)
DM={k:max(np.abs(3*tr(a,3,A)*tr(k+1-a,2,Bq+np.pi/4)).max() for a in range(k+2)) for k in (1,2,3)}
fr=np.fft.fftfreq(m,1/m); w1,w2=np.meshgrid(2*np.pi*fr,2*np.pi*fr,indexing="ij"); rad=np.maximum(abs(w1),abs(w2))/(np.pi*m); up=4
def interp(v,k,c):
    """v: n x R on the lattice. returns low-passed values on the lattice and the largest derivative of order k+1"""
    Z=np.fft.fft2(v.reshape(m,m,-1),axes=(0,1))*((rad<=c)&(rad<1-1e-9))[:,:,None]; lo=np.fft.ifft2(Z,axes=(0,1)).real; M=m*up; ix=np.fft.fftfreq(m,1/m).astype(int)%M; mx=0
    for a in range(k+2):
        F=np.zeros((M,M,v.shape[1]),complex); F[np.ix_(ix,ix)]=Z*((1j*w1)**a*(1j*w2)**(k+1-a))[:,:,None]; mx=np.maximum(mx,abs(np.fft.ifft2(F,axes=(0,1)).real).max((0,1))*up**2)
    return lo.reshape(n,-1),mx
TT={k:local_whitener(S,q,k,16.) for k,q in ((1,12),(2,20),(3,30))}; GG={k:blocks(S[a],3) for k,(T,a) in TT.items()}; U={"H=1/2":ch(lbm_cov(S)),"H=2":ch(mwB(S,.15))}; Lx=U["H=1/2"]
print("# n",n,"derivative bounds",{k:round(float(v),1) for k,v in DM.items()},"\nu|k|f|size|size without m|mean |bias|/sd|sd|max|m| relative to mean abs increment of u",flush=True)
acc={}
for rep in range(0,R,100):
    r=100; x=Lx@rng.normal(size=(n,r)); Wx=W@x; us={h:F@rng.normal(size=(n,r)) for h,F in U.items()}
    for k,(T,a) in TT.items():
        Tx,Tw=T@x,T@Wx; v=np.zeros((n,r)); P=[]
        for j in range(9):
            i=np.where(GG[k]==j)[0]; z1,z2=Tx[i],Tw[i]; e=z2-z1*((z1*z2).sum(0)/(z1*z1).sum(0)); w=T[i].T@(e/(e*e).sum(0)); P.append(w); c=n*w; B=3*np.abs(c[np.abs(c)>0]).mean(); t=np.where(abs(c)<=B,c,0); v+=t/(w*t).sum(0)
        bst=None
        for c in (1.,.7,.5,.35):
            lo,mx=interp(v,k,c); q=lo/mx; b=np.array([(w*q).sum(0) for w in P]); s=b.mean(0)
            if bst is None: bst=[s.copy(),q,b]
            else: l=s>bst[0]; bst[0][l]=s[l]; bst[1][:,l]=q[:,l]; bst[2][:,l]=b[:,l]
        for h,u in us.items():
            e=np.array([(w*u).sum(0) for w in P]); inc=np.abs(np.diff(u.reshape(m,m,-1),axis=0)).mean()
            for f in (0,1,3,10):
                Bk=e+f*DM[k]*bst[2]; t=Bk.mean(0)/(Bk.std(0,ddof=1)/3); acc.setdefault((h,k,f),[]).append(np.c_[abs(t)>cr,f*DM[k]*bst[0],e.mean(0),np.full(r,f*DM[k]*abs(bst[1]).max()/inc)])
for (h,k,f),z in acc.items(): z=np.concatenate(z); print(f"{n}|{h}|{k}|{f}|{z[:,0].mean():.4f}|{z[:,1].mean()/z[:,2].std():.3f}|{z[:,2].std():.4f}|{z[:,3].mean():.3f}",flush=True)
