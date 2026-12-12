"""Extensions with k=2 and 20 predecessors: several directions of the ordering, alternatives to the block t test, and a mean-square differentiable error.
Methods: one direction (33 degrees) with nine blocks; average of the block estimates over four directions (33, 123, 213, 303) in common blocks; pooled regression on the filtered data with the
C-SCPC test of Mueller-Watson 2023 and with a Bartlett estimator (cut-off 4 and 8 average spacings, normal critical value). Error laws: those of designs.py and a Matern field with smoothness 3/2,
covariance (1+r/.15)exp(-r/.15). For Matern also k=1. usage: mc8_extensions.py site R Rc"""
import sys
from designs import *; from cscpc import *; from scipy import stats
site,R,Rc=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); rng=np.random.default_rng([8808,len(site),sum(map(ord,site))]); S,W=sites(site,rng); n=len(S); mu=confounder(S); cr=stats.t.ppf(.975,8); gs=blocks(S,3)
AN=.5773+np.arange(4)*np.pi/2; TT=[local_whitener(S,20,2,16.,a) for a in AN]; T1,a1=local_whitener(S,12,1,16.); T,a=TT[0]; Sk=S[a]; D=dist(Sk); np.fill_diagonal(D,0); D=D/D.max(); C=CSCPC(D); area=1. if S[:,1].max()>.9 else S[:,1].max(); h=(area/n)**.5
Dm=dist(S); np.fill_diagonal(Dm,0); F0=laws(S); s=Dm/.15; F0["Matern, 3/2"]=cholesky((1+s)*np.exp(-s)+1e-9*np.eye(n),lower=True)
def gb(T,a,Y,Xs): g=gs[a]; return np.array([fit_scores(T[np.where(g==j)[0]],Y,Xs)[0] for j in range(9)])
tt=lambda B:B.mean(0)/(B.std(0,ddof=1)/3); ln=lambda B:np.mean(2*cr*B.std(0,ddof=1)/3); rj=lambda t,c=cr:np.mean(abs(t)>c)
print("#",site,"n",n,"kept",[len(x[1]) for x in TT],"C-SCPC q",C.q,"\nsite|law|conf|size: one direction|four directions|k=1|C-SCPC|Bartlett 4h|Bartlett 8h|length: one|four|k=1|C-SCPC|B4|B8|power .25: one|four|k=1|C-SCPC|B4|B8|sd: one|four|pooled|largest size over single directions|smallest",flush=True)
for nm,F in F0.items():
    u0,x0=draw(F,R,rng),draw(F,R,rng)
    for cf in (0,1):
        x=x0+cf*mu; Wx=W@x; o={}
        for th in (0.,.25):
            y=u0+cf*mu+th*Wx; B=[gb(*q,y,[x,Wx]) for q in TT]; A=np.mean(B,0); B1=gb(T1,a1,y,[x,Wx]); b,v,e=fit_scores(T,y,[x,Wx]); r=[rj(tt(B[0])),rj(tt(A)),rj(tt(B1))]; L=[ln(B[0]),ln(A),ln(B1)]
            Ty,Tx,Tw=T@y[:,:Rc],T@x[:,:Rc],T@Wx[:,:Rc]; k=l=0
            for j in range(Rc): bb,se,cv=C(Ty[:,j],np.column_stack([Tx[:,j],Tw[:,j]]),1); k+=abs(bb)>cv*se; l+=2*cv*se
            r.append(k/Rc); L.append(l/Rc)
            for c in (4,8): t=t_hac(b,v,e,Sk,c*h); r.append(rj(t,1.96)); L.append(np.mean(2*1.96*abs(b/t)))
            o[th]=(r,L,[B[0].mean(0).std(),A.mean(0).std(),b.std()],[rj(tt(z)) for z in B])
        z=o[0.]; print(f"{site}|{nm}|{cf}|"+"|".join(f"{q:.4f}" for q in z[0]+z[1]+o[.25][0]+z[2]+[max(z[3]),min(z[3])]),flush=True)
