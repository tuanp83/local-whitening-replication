"""Application with the order chosen by the rule of order.py from the set {3,4} (Section 4.3: unit roots with short-run dynamics over a fixed distance on the map).
Columns: name|n|k-hat|own only: b,h|joint own: b,h|neighbour: b,h"""
import numpy as np, csv
from scipy import stats
from order import *; from app_tailap_MW import A,h,gd,ll,y
PJ={int(float(q[0])):list(map(float,q[2:4])) for q in csv.reader(open('../data/Chetty_Data_proj.csv'))}; cz=A[:,0].astype(int); Pj=np.array([PJ[c] for c in cz])
ad=list(csv.reader(open('../data/CZadj_matrix.csv'))); ai=[int(float(v)) for v in ad[0][1:]]; M=np.array([[float(v or 0) for v in q[1:]] for q in ad[1:]]); pos={c:i for i,c in enumerate(ai)}; ix=[pos[c] for c in cz]; M=M[np.ix_(ix,ix)]; np.fill_diagonal(M,0); M=(M>0)*1.
names="FracBlack RacSeg SegPov25 FracCom15 HIPC Gini IncSh1 TSR TSPerc HSDrop SCInd FracRel CrimeR FracSM FracDiv FracMar LocTR ColPC ColTui ColGrad ManShare ChImp TLFPR MigIRate MigORate FracFor".split()
z=lambda a:((a-a.mean())/a.std(ddof=1))[:,None]; cr=stats.t.ppf(.975,8)
for v in names:
    x=A[:,h.index(v)]; ok=~np.isnan(x+y); n=ok.sum(); W=M[np.ix_(ok,ok)]; D=gd(ll[ok]); D0=D+np.eye(n)*9e9; iso=np.where(W.sum(1)==0)[0]; W[iso,D0[iso].argmin(1)]=1; W=W/W.sum(1,keepdims=True)
    X,Y,S=z(x[ok]),z(y[ok]),Pj[ok]; WX=W@X; S=S-S.min(0); S=S/S.max(); o=Order(S,ks=(3,4)); k=o.choose(Y,X,kmin=3)[0]; r=[]
    for XX in ([X],[WX,X],[X,WX]): t,B=t_group(o.T[k],Y,XX,o.g[k]); r+=[B.mean(),cr*B.std(ddof=1)/3]
    print(v,n,k,"|".join(f"{c:.3f}" for c in r),sep="|",flush=True)
