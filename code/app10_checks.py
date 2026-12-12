"""Application, checks for Section 6 with the order k-hat chosen from {3,4} (one direction, 33 degrees, nine blocks):
(1) Assumption 5 in each block g for the regression on (x, Wx): smallest eigenvalue of the correlation matrix of the filtered regressors (Tx, TWx), and smallest eigenvalue of
    Q_g^{-1/2} R_g'T_g T_g'R_g Q_g^{-1/2}, R_g = T_g (x, Wx), Q_g = R_g'R_g, which bounds n|w|^2 for the weights w of the block estimate on y from below (Section 3.2),
    divided by the average squared norm of the rows of T_g, which is its value when the rows are orthogonal; minimum over blocks;
(2) the order chosen when the denominator of the statistic of the rule uses all sites instead of every ceil(n^(1/3))-th site;
(3) averages over four directions of the ordering (33,123,213,303 degrees) of the filters of order k-hat in common blocks;
(4) the neighbour coefficient for each of the four directions separately (own blocks), order k-hat.
Columns: name|n|k-hat|k-hat (all sites)|min corr eigenvalue|min ratio eigenvalue|four directions: own only b,h|joint own b,h|neighbour b,h|neighbour b,h for each direction"""
import numpy as np, csv
from scipy import stats
from order import *; from app_tailap_MW import A,h,gd,ll,y
PJ={int(float(q[0])):list(map(float,q[2:4])) for q in csv.reader(open('../data/Chetty_Data_proj.csv'))}; cz=A[:,0].astype(int); Pj=np.array([PJ[c] for c in cz])
ad=list(csv.reader(open('../data/CZadj_matrix.csv'))); ai=[int(float(v)) for v in ad[0][1:]]; M=np.array([[float(v or 0) for v in q[1:]] for q in ad[1:]]); pos={c:i for i,c in enumerate(ai)}; ix=[pos[c] for c in cz]; M=M[np.ix_(ix,ix)]; np.fill_diagonal(M,0); M=(M>0)*1.
names="FracBlack RacSeg SegPov25 FracCom15 HIPC Gini IncSh1 TSR TSPerc HSDrop SCInd FracRel CrimeR FracSM FracDiv FracMar LocTR ColPC ColTui ColGrad ManShare ChImp TLFPR MigIRate MigORate FracFor".split()
z=lambda a:((a-a.mean())/a.std(ddof=1))[:,None]; cr=stats.t.ppf(.975,8); AN=.5773+np.arange(4)*np.pi/2; R=[]
for v in names:
    x=A[:,h.index(v)]; ok=~np.isnan(x+y); n=ok.sum(); W=M[np.ix_(ok,ok)]; D=gd(ll[ok]); D0=D+np.eye(n)*9e9; iso=np.where(W.sum(1)==0)[0]; W[iso,D0[iso].argmin(1)]=1; W=W/W.sum(1,keepdims=True)
    X,Y,S=z(x[ok]),z(y[ok]),Pj[ok]; WX=W@X; S=S-S.min(0); S=S/S.max(); o=Order(S,ks=(3,4)); k=o.choose(Y,X,kmin=3)[0]; kf=Order(S,ks=(3,4),full=True).choose(Y,X,kmin=3)[0]
    T=o.T[k]; g=o.g[k]; e1=[];e2=[]
    for j in range(9):
        Tg=T[np.where(g==j)[0]]; Rg=np.column_stack([Tg@X,Tg@WX]); e1.append(np.linalg.eigvalsh(np.corrcoef(Rg.T)).min())
        Q=Rg.T@Rg; w,V=np.linalg.eigh(Q); Qm=V@np.diag(w**-.5)@V.T; P=Tg.T@Rg; e2.append(np.linalg.eigvalsh(Qm@(P.T@P)@Qm).min()/(Tg.multiply(Tg).sum()/Tg.shape[0]))
    gc=blocks(S,3); TT=[local_whitener(S,QK[k],k,16.,a) for a in AN]; f4=[]
    for XX in ([X],[WX,X],[X,WX]):
        B=np.mean([[fit_scores(t_[np.where(gc[a_]==j)[0]],Y,XX)[0][0] for j in range(9)] for t_,a_ in TT],0); f4+=[B.mean(),cr*B.std(ddof=1)/3]
    for t_,a_ in TT: B=t_group(t_,Y,[X,WX],blocks(S[a_],3))[1][:,0]; f4+=[B.mean(),cr*B.std(ddof=1)/3]
    r=[min(e1),min(e2)]+f4; R.append([k,kf]+r); print(v,n,k,kf,"|".join(f"{q:.3f}" for q in r),sep="|",flush=True)
R=np.array(R); sg=lambda i:int((abs(R[:,i])>R[:,i+1]).sum())
print("# k-hat equal with all sites:",int((R[:,0]==R[:,1]).sum()),"of",len(R),"; min corr eigenvalue: min %.3f median %.3f; min ratio eigenvalue: min %.3f median %.3f"%(R[:,2].min(),np.median(R[:,2]),R[:,3].min(),np.median(R[:,3])))
print("# four directions, significant (own only, own joint, neighbour):",[sg(i) for i in (4,6,8)],"median half-length neighbour %.3f"%np.median(R[:,9]),"own only %.3f"%np.median(R[:,5]))
print("# neighbour significant by direction:",[[names[i] for i in range(len(R)) if abs(R[i,10+2*j])>R[i,11+2*j]] for j in range(4)],"; median half-length by direction",[round(float(np.median(R[:,11+2*j])),3) for j in range(4)])
