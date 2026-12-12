"""Application, further results. Order k of the filter as in app4_order.txt.
(1) one direction (33 degrees), and averages over four directions (33,123,213,303) in common blocks; (2) pooled regression on the filtered data with the C-SCPC critical value;
(3) zones without an adjacent zone in the sample; (4) bound on the share of measurement error: the intercept (nugget) nu of a semivariogram nu+c h^(2H) fitted to pairs up to 250 km bounds the variance of an error that is
independent across zones; factors = elements of F=I-Q^{-1}Q_e (limit of the estimates = F times the coefficients), Q the moment matrix of the filtered regressors and Q_e that of the filtered error with variance nu."""
import numpy as np, csv
from scipy import stats
from order import QK,dist; from lw import *; from cscpc import *; from app_tailap_MW import A,h,gd,ll,y
PJ={int(float(q[0])):list(map(float,q[2:4])) for q in csv.reader(open('../data/Chetty_Data_proj.csv'))}; cz=A[:,0].astype(int); Pj=np.array([PJ[c] for c in cz])
ad=list(csv.reader(open('../data/CZadj_matrix.csv'))); ai=[int(float(v)) for v in ad[0][1:]]; M=np.array([[float(v or 0) for v in q[1:]] for q in ad[1:]]); pos={c:i for i,c in enumerate(ai)}; ix=[pos[c] for c in cz]; M=M[np.ix_(ix,ix)]; np.fill_diagonal(M,0); M=(M>0)*1.
KH={q.split("|")[0]:int(q.split("|")[2]) for q in open('../results/app4_order.txt') if q.count("|")>5 and not q.startswith("#")}
import os
if os.environ.get('ORDERS')=='34': KH={q.split('|')[0]:int(q.split('|')[2]) for q in open('../results/app6_order3.txt')}  # orders chosen from {3,4} (app6_order3.py)
z=lambda a:((a-a.mean())/a.std(ddof=1))[:,None]; cr=stats.t.ppf(.975,8); AN=.5773+np.arange(4)*np.pi/2
hav=lambda L:(lambda p,l:2*6371*np.arcsin(np.sqrt(np.clip(np.sin((p[:,None]-p)/2)**2+np.cos(p)[:,None]*np.cos(p)*np.sin((l[:,None]-l)/2)**2,0,1))))(np.radians(L[:,0]),np.radians(L[:,1]))
def nugget(x,D):
    i,j=np.triu_indices(len(x),1); d=D[i,j]; s=d<250; d=d[s]; g=.5*(x[i[s]]-x[j[s]])**2; e=np.quantile(d,np.linspace(0,1,16)); b=np.clip(np.searchsorted(e,d,"right")-1,0,14); w=np.bincount(b); hh=np.bincount(b,d)/w; gg=np.bincount(b,g)/w; best=(np.inf,)
    for H in np.arange(.05,1,.05):
        F=np.column_stack([np.ones(15),(hh/100)**(2*H)]); c=np.linalg.lstsq(F,gg,rcond=None)[0]
        if c[0]<0: c=np.r_[0,(F[:,1]@gg)/(F[:,1]@F[:,1])]
        if c[1]<0: c=np.r_[gg.mean(),0.]
        r=((gg-F@c)**2).sum()
        if r<best[0]: best=(r,c[0],H)
    return best[1],best[2],gg[0],hh[0]
R=[]; lat=ll
print("name|n|k|isolated|one: own-only b,h; joint own b,h; neighbour b,h|four: same|C-SCPC on filtered data: same|nugget|H|semivariogram at shortest bin|factor own only|factor own|factor neighbour|effect of the own coefficient on the neighbour coefficient")
for v,k in KH.items():
    x=A[:,h.index(v)]; ok=~np.isnan(x+y); n=ok.sum(); W=M[np.ix_(ok,ok)]; D=gd(ll[ok]); D0=D+np.eye(n)*9e9; iso=np.where(W.sum(1)==0)[0]; W[iso,D0[iso].argmin(1)]=1; W=W/W.sum(1,keepdims=True); X,Y,S=z(x[ok]),z(y[ok]),Pj[ok]; WX=W@X; S=S-S.min(0); S=S/S.max(); g=blocks(S,3)
    TT=[local_whitener(S,QK[k],k,16.,a) for a in AN]; o=[]; T,a=TT[0]; D1=dist(S[a]); np.fill_diagonal(D1,0); C=CSCPC(D1/D1.max()); f4=[];fc=[]
    for XX in ([X],[WX,X],[X,WX]):
        t,B=t_group(T,Y,XX,blocks(S[a],3)); o+=[B.mean(),cr*B.std(ddof=1)/3]; B=np.mean([[fit_scores(t_[np.where(g[a_]==j)[0]],Y,XX)[0][0] for j in range(9)] for t_,a_ in TT],0); f4+=[B.mean(),cr*B.std(ddof=1)/3]
        b,se,cv=C((T@Y)[:,0],np.column_stack([T@XX[-1]]+[T@q for q in XX[:-1]]),0); fc+=[b,cv*se]
    km=hav(ll[ok]) if np.abs(ll[ok]).max()>10 else hav(np.degrees(ll[ok])); nu,H,g0,h0=nugget(X[:,0],km); TX=np.column_stack([T@X,T@WX]); Q=TX.T@TX; TW=T@W; Td=T.toarray(); Qe=nu*np.array([[(Td**2).sum(),(Td*TW).sum()],[(Td*TW).sum(),(TW**2).sum()]]); F=np.eye(2)-np.linalg.solve(Q,Qe)
    r=o+f4+fc+[nu,H,g0,1-Qe[0,0]/Q[0,0],F[0,0],F[1,1],F[1,0]]; R.append(r+[len(iso)]); print(v,n,k,len(iso),"|".join(f"{q:.3f}" for q in r),sep="|",flush=True)
R=np.array(R); sg=lambda i:int((abs(R[:,i])>R[:,i+1]).sum()); print("# significant (own only, own joint, neighbour): one",[sg(i) for i in (0,2,4)],"four",[sg(i) for i in (6,8,10)],"C-SCPC",[sg(i) for i in (12,14,16)]); print("# median half-lengths",np.median(R[:,1:18:2],0).round(3)); print("# isolated min,max,median",R[:,-1].min(),R[:,-1].max(),np.median(R[:,-1])); print("# factors min, quartiles, max",*[np.percentile(R[:,i],[0,25,50,75,100]).round(2) for i in (21,22,23)]); nm=list(KH); ok=R[:,23]>=.75; u=abs(R[:,24]*R[:,2]); print("# characteristics with factor >=.75:",ok.sum(),"|F10 b| max %.3f median %.3f, relative to half-length max %.2f; largest |F10| %.3f"%(u[ok].max(),np.median(u[ok]),(u/R[:,5])[ok].max(),abs(R[ok,24]).max())); print("# neighbour significant: four",[nm[i] for i in np.where(abs(R[:,10])>R[:,11])[0]],"C-SCPC",[nm[i] for i in np.where(abs(R[:,16])>R[:,17])[0]])
