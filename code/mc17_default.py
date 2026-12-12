"""Default procedure: order k-hat in {3,4} chosen by the rule of order.py, one direction of the ordering (33 degrees), nine blocks. Compared with k=0,1,2,3 and with the average
of the filters of order k-hat for four directions of the ordering (33, 123, 213 and 303 degrees) in common blocks, and with GLS and the C-SCPC test
for the law added here (unit root driven by an exponential field with range 0.15, exponent 2) and for LBM (the other GLS results are in mc1). Six laws of designs.py and the added law,
with and without the confounder of designs.py, nominal 5 per cent tests of theta=0. Power by adding theta*Wx to y (the rule is applied again). Saves results for the power curves.
usage: mc17_default.py site R"""
import sys
from order import *; from designs import *; from cscpc import *; from mc6_gls_poly import batch; from mwfield import mwB
from scipy import stats
site,R=sys.argv[1],int(sys.argv[2]); rng=np.random.default_rng([1717,len(site),sum(map(ord,site))]); S,W=sites(site,rng); n=len(S); mu=confounder(S); cr=stats.t.ppf(.975,8)
AN=.5773+np.arange(4)*np.pi/2; o=Order(S,ks=(3,4),B=2000); gc=blocks(S,3)
T1={k:local_whitener(S,q,k,16.) for k,q in ((0,12),(1,12),(2,20),(3,30),(4,42))}; g1={k:blocks(S[a],3) for k,(T,a) in T1.items()}
TD={k:[local_whitener(S,QK[k],k,16.,a) for a in AN] for k in (3,4)}; RW={k:[[np.where(gc[a]==j)[0] for j in range(9)] for T,a in TD[k]] for k in (3,4)}
D=dist(S); np.fill_diagonal(D,0); D=D/D.max(); C=CSCPC(D); Hg=lbm_gls(D); TH=np.round(np.arange(0,.425,.025),3)
def avgB(k,y,XX): return np.mean([[fit_scores(T[r],y,XX)[0] for r in rw] for (T,a),rw in zip(TD[k],RW[k])],0)
tst=lambda B:B.mean(0)/(B.std(0,ddof=1)/3)
L=laws(S); L["Unit root, range 0.15"]=cholesky(mwB(S,.15)+1e-11*np.eye(n),lower=True); save={}
print("#",site,"n",n,"R",R,"kept",{k:len(a) for k,(T,a) in T1.items()},{k:[len(a) for T,a in TD[k]] for k in TD},"cscpc q",C.q,flush=True)
print("law|conf|size k0|k1|k2|k3|rule|avg4|power .25 k2|rule|avg4|length k2|rule|avg4|share k-hat=3|GLS size|power .25|length|sd of theta-hat: k2|rule|avg4|GLS",flush=True)
for nm,F in L.items():
    x0,u0=draw(F,R,rng),draw(F,R,rng)
    for cf in (0,1):
        x=x0+cf*mu; Wx=W@x; y=u0+cf*mu; XX=[x,Wx]; row=[]
        B1={k:np.array([fit_scores(T[np.where(g1[k]==j)[0]],y,XX)[0] for j in range(9)]) for k,(T,a) in T1.items()}
        BA={k:avgB(k,y,XX) for k in (3,4)}; r=np.arange(R)
        def default(th):
            kh=o.choose(y+th*Wx,x,kmin=3); m=(kh==3)[None]; return np.where(m,B1[3],B1[4])+th,np.where(m,BA[3],BA[4])+th,kh
        Br,Bd,kh=default(0.); Br25,Bd25,_=default(.25)
        sz=[np.mean(abs(tst(B1[k]))>cr) for k in (0,1,2,3)]+[np.mean(abs(tst(Br))>cr),np.mean(abs(tst(Bd))>cr)]
        pw=[np.mean(abs(tst(B1[2]+.25))>cr),np.mean(abs(tst(Br25))>cr),np.mean(abs(tst(Bd25))>cr)]
        ln=[np.mean(2*cr*B.std(0,ddof=1)/3) for B in (B1[2],Br,Bd)]
        gl=[np.nan]*3; sd=[B1[2].mean(0).std(),Br.mean(0).std(),Bd.mean(0).std(),np.nan]
        if nm=="Unit root, range 0.15" or (nm=="LBM" and cf==0):
            Rc=min(R,1000); b=[];se=[];cv=[]
            for s0 in range(0,Rc,250):
                z=batch(C,Hg@y[:,s0:s0+250],[Hg@x[:,s0:s0+250],Hg@Wx[:,s0:s0+250]],None); b.append(z[0]); se.append(z[1]); cv.append(z[2])
            b,se,cv=map(np.concatenate,(b,se,cv)); gl=[np.mean(abs(b)>cv*se),np.mean(abs(b+.25)>cv*se),np.mean(2*cv*se)]; sd[3]=b.std()
            if nm=="LBM": save.update(gls_b=b,gls_se=se,gls_cv=cv)
        if nm=="LBM" and cf==0:
            save.update(theta=TH,k2=np.array([np.mean(abs(tst(B1[2]+th))>cr) for th in TH]),rule=np.array([np.mean(abs(tst(default(th)[0]))>cr) for th in TH]),avg4=np.array([np.mean(abs(tst(default(th)[1]))>cr) for th in TH]),gls=np.array([np.mean(abs(save['gls_b']+th)>save['gls_cv']*save['gls_se']) for th in TH]))
        print(f"{nm}|{cf}|"+"|".join(f"{v:.4f}" for v in sz+pw+ln+[np.mean(kh==3)]+gl+sd),flush=True)
np.savez(f"../results/mc17_{site.split()[0]}.npz",**save)
