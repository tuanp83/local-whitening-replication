"""Application: are the coefficients the same in the nine blocks? Q=sum_g (b_g-b_w)^2/v_g with inverse-variance weights, v_g from a Bartlett window (cut-off 4 spacings) on the filtered data of block g.
The critical value of Q is simulated at the same sites with the observed regressor held fixed, homogeneous coefficients and LBM errors (B draws). Order k as in app4_order.txt.
Also the pooled estimate and the unweighted block average. Targets: own effect without neighbours; own and neighbour effect in the regression with both."""
import numpy as np, csv
from order import QK,dist; from lw import *; from lib import lbm_cov; from scipy.linalg import cholesky; from app_tailap_MW import A,h,gd,ll,y
PJ={int(float(q[0])):list(map(float,q[2:4])) for q in csv.reader(open('../data/Chetty_Data_proj.csv'))}; cz=A[:,0].astype(int); Pj=np.array([PJ[c] for c in cz])
ad=list(csv.reader(open('../data/CZadj_matrix.csv'))); ai=[int(float(v)) for v in ad[0][1:]]; M=np.array([[float(v or 0) for v in q[1:]] for q in ad[1:]]); pos={c:i for i,c in enumerate(ai)}; ix=[pos[c] for c in cz]; M=M[np.ix_(ix,ix)]; np.fill_diagonal(M,0); M=(M>0)*1.
KH={q.split("|")[0]:int(q.split("|")[2]) for q in open('../results/app4_order.txt') if q.count("|")>5 and not q.startswith("#")}
import os
if os.environ.get('ORDERS')=='34': KH={q.split('|')[0]:int(q.split('|')[2]) for q in open('../results/app6_order3.txt')}  # orders chosen from {3,4} (app6_order3.py)
z=lambda a:((a-a.mean())/a.std(ddof=1))[:,None]; B=2000; rng=np.random.default_rng(707)
def Q(TY,TX,g,Ks):
    b=[];v=[]
    for j in range(9):
        I=g==j; X=TX[I]; P=np.linalg.solve(X.T@X,X.T)[-1]; c=np.linalg.lstsq(X,TY[I],rcond=None)[0]; e=(TY[I]-X@c)*P[:,None]; b.append(c[-1]); v.append((e*(Ks[np.ix_(I,I)]@e)).sum(0))
    b,v=np.array(b),np.array(v); w=1/v; m=(w*b).sum(0)/w.sum(0); return (w*(b-m)**2).sum(0),b
print("name|target|block mean|pooled|min|max|Q|simulated 5% cv|p"); out={}
for nm,k in KH.items():
    x=A[:,h.index(nm)]; ok=~np.isnan(x+y); n=ok.sum(); W=M[np.ix_(ok,ok)]; D=gd(ll[ok])+np.eye(n)*9e9; iso=np.where(W.sum(1)==0)[0]; W[iso,D[iso].argmin(1)]=1; W/=W.sum(1,keepdims=True); X,Y,S=z(x[ok]),z(y[ok]),Pj[ok]; S=S-S.min(0); S=S/S.max()
    T,a=local_whitener(S,QK[k],k,16.); g=blocks(S[a],3); bw=4*n**-.5*np.sqrt(S[:,1].max()); s=S[a]; Ks=np.prod(np.maximum(1-np.abs(s[:,None]-s[None])/bw,0),axis=2); U=T@(cholesky(lbm_cov(S)+1e-10*np.eye(n),lower=True)@rng.normal(size=(n,B))); WX=W@X
    for t,XX in (("own only",[X]),("own",[WX,X]),("neighbour",[X,WX])):
        TX=np.column_stack([T@q for q in XX]); q0,b=Q(T@Y,TX,g,Ks); qs,_=Q(U,TX,g,Ks); p=np.mean(qs>=q0[0]); pool=np.linalg.lstsq(TX,T@Y,rcond=None)[0][-1,0]; out.setdefault(t,[]).append(p)
        print(f"{nm}|{t}|{b.mean():.3f}|{pool:.3f}|{b.min():.3f}|{b.max():.3f}|{q0[0]:.1f}|{np.quantile(qs,.95):.1f}|{p:.4f}",flush=True)
for t,p in out.items(): print("#",t,"p<0.05:",sum(q<.05 for q in p),"p<0.01:",sum(q<.01 for q in p),"of",len(p))
