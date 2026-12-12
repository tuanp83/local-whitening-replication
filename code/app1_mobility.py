"""Application: absolute upward mobility and 26 commuting-zone characteristics (data of Mueller-Watson 2024 replication files).
Own effects (bivariate) and own plus neighbour effects. LBM-GLS with C-SCPC against local whitening with nine-block t."""
import numpy as np, csv
from scipy import stats
st=[q[2] for q in list(csv.reader(open('../data/Chetty_Data_contiguousUS.csv',encoding='utf-8-sig')))[1:]]
def ols_cl(y,X,g):
    n=len(y); Z=np.column_stack([np.ones(n)]+X); Q=np.linalg.inv(Z.T@Z); b=Q@Z.T@y; e=y-Z@b; u=np.unique(g); G=len(u); sc=np.array([Z[g==a].T@e[g==a] for a in u]); V=Q@sc.T@sc@Q*G/(G-1)*(n-1)/(n-Z.shape[1]); return b[1:],np.sqrt(np.diag(V))[1:]*stats.t.ppf(.975,G-1)
from lw import *; from cscpc import *; from app_tailap_MW import A,h,gd,ll,y
P={int(float(q[0])):list(map(float,q[2:4])) for q in csv.reader(open('../data/Chetty_Data_proj.csv'))}; cz=A[:,0].astype(int); Pj=np.array([P.get(c,[np.nan]*2) for c in cz])
ad=list(csv.reader(open('../data/CZadj_matrix.csv'))); ai=[int(float(v)) for v in ad[0][1:]]; M=np.array([[float(v or 0) for v in q[1:]] for q in ad[1:]]); assert ai==[int(float(q[0])) for q in ad[1:]]; pos={c:i for i,c in enumerate(ai)}; ix=[pos[c] for c in cz]; M=M[np.ix_(ix,ix)]; np.fill_diagonal(M,0); M=(M>0)*1.
print("# n",len(cz),"missing proj",np.isnan(Pj).sum(),"links per zone",M.sum(1).mean().round(2),"zones without links",(M.sum(1)==0).sum())
names="FracBlack RacSeg SegPov25 FracCom15 HIPC Gini IncSh1 TSR TSPerc HSDrop SCInd FracRel CrimeR FracSM FracDiv FracMar LocTR ColPC ColTui ColGrad ManShare ChImp TLFPR MigIRate MigORate FracFor".split()
z=lambda a:(a-a.mean())/a.std(ddof=1); cr=stats.t.ppf(.975,8)
for v in names:
    x=A[:,h.index(v)]; ok=~np.isnan(x+y); n=ok.sum(); W=M[np.ix_(ok,ok)]; D0=gd(ll[ok])+np.eye(n)*9; iso=np.where(W.sum(1)==0)[0]; W[iso,D0[iso].argmin(1)]=1; W=W/W.sum(1,keepdims=True); ys,xs=z(y[ok]),z(x[ok]); Wx=W@xs; D=gd(ll[ok]); D=D/D.max(); C=CSCPC(D); H=lbm_gls(D); S=Pj[ok]; o=[]
    gs=np.array(st)[ok]
    for X in ([xs],[xs,Wx]):
        bo,co=ols_cl(ys,X,gs)
        for j in range(len(X)):
            b,se,cv=C(H@ys,H@np.column_stack(X),j); o+=[bo[j],co[j],b,cv*se]
            for k,q in ((1,12),(2,20)):
                T,a=local_whitener(S,q,k,16.); Y=ys[:,None]; XX=[w[:,None] for w in X]; XX=XX[:j]+XX[j+1:]+[XX[j]]; t,B=t_group(T,Y,XX,blocks(S[a],3)); o+=[B.mean(),cr*B.std(ddof=1)/3]
    print(v,n,"|".join(f"{c:.3f}" for c in o),sep="|",flush=True)
