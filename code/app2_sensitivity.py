"""Sensitivity of the application to filter order, predecessors, direction of the ordering and number of blocks.
Columns: own effects significant (own-only regression), own effects and neighbour effects significant (joint regression), median half-lengths."""
import numpy as np, csv
from scipy import stats
from lw import *; from app_tailap_MW import A,h,gd,ll,y
PJ={int(float(q[0])):list(map(float,q[2:4])) for q in csv.reader(open('../data/Chetty_Data_proj.csv'))}; cz=A[:,0].astype(int); Pj=np.array([PJ[c] for c in cz])
ad=list(csv.reader(open('../data/CZadj_matrix.csv'))); ai=[int(float(v)) for v in ad[0][1:]]; M=np.array([[float(v or 0) for v in q[1:]] for q in ad[1:]]); pos={c:i for i,c in enumerate(ai)}; ix=[pos[c] for c in cz]; M=M[np.ix_(ix,ix)]; np.fill_diagonal(M,0); M=(M>0)*1.
names="FracBlack RacSeg SegPov25 FracCom15 HIPC Gini IncSh1 TSR TSPerc HSDrop SCInd FracRel CrimeR FracSM FracDiv FracMar LocTR ColPC ColTui ColGrad ManShare ChImp TLFPR MigIRate MigORate FracFor".split()
z=lambda a:(a-a.mean())/a.std(ddof=1); D_=[]
for v in names:
    x=A[:,h.index(v)]; ok=~np.isnan(x+y); n=ok.sum(); W=M[np.ix_(ok,ok)]; D0=gd(ll[ok])+np.eye(n)*9; iso=np.where(W.sum(1)==0)[0]; W[iso,D0[iso].argmin(1)]=1; W=W/W.sum(1,keepdims=True); xs=z(x[ok]); D_.append((v,Pj[ok],z(y[ok])[:,None],xs[:,None],(W@xs)[:,None]))
base=dict(k=2,q=20,an=.5773,r=3); V=[("baseline",{})]+[(f"direction {int(round(np.degrees(a)))}",dict(an=a)) for a in (0.02,.5773+np.pi/2,.5773+np.pi,.5773+1.5*np.pi)]+[("q=15",dict(q=15)),("q=25",dict(q=25)),("G=4",dict(r=2)),("G=16",dict(r=4)),("k=1, q=12",dict(k=1,q=12)),("k=3, q=30",dict(k=3,q=30))]
for nm,c in V:
    p={**base,**c}; R=[]
    for v,S,Y,X,WX in D_:
        T,a=local_whitener(S,p['q'],p['k'],16.,p['an']); g=blocks(S[a],p['r']); G=p['r']**2; cr=stats.t.ppf(.975,G-1); o=[]
        for XX in ([X],[WX,X],[X,WX]): t,B=t_group(T,Y,XX,g); o+=[abs(t[0])>cr,cr*B.std(ddof=1)/G**.5]
        R.append(o)
    R=np.array(R,float); print(nm,*R[:,::2].sum(0).astype(int),*np.median(R[:,1::2],0).round(2),"neighbour:",[D_[i][0] for i in np.where(R[:,4])[0]],sep="|",flush=True)
