"""Size (theta=0) and power (theta=.25) of nominal 5% tests on the neighbour coefficient. One process per site design."""
import sys, numpy as np
from scipy import stats
from designs import *; from cscpc import *
site=sys.argv[1]; R=2000; Rc=1000; rng=np.random.default_rng([2026,len(site),sum(map(ord,site))])
S,W=sites(site,rng); n=len(S); mu=confounder(S); D=dist(S); np.fill_diagonal(D,0); D=D/D.max(); C=CSCPC(D); H=lbm_gls(D); cr=stats.t.ppf(.975,8)
TT=[local_whitener(S,q,k,Lam=16.) for k,q in ((0,12),(1,12),(2,20))]; g=[blocks(S[a],3) for _,a in TT]
print("#",site,"n",n,"kept",[len(a) for _,a in TT],"cscpc q",C.q,flush=True)
for nm,F in laws(S).items():
    u0,x0=draw(F,R,rng),draw(F,R,rng)
    for cf in (0,1):
        x=x0+cf*mu; Wx=W@x; out=[]
        for th in (0.,.25):
            y=u0+cf*mu+th*Wx; row=[]
            hy,hx,hw=H@y[:,:Rc],H@x[:,:Rc],H@Wx[:,:Rc]; rj=0; ln=0
            for r in range(Rc):
                b,se,cv=C(hy[:,r],np.column_stack([hx[:,r],hw[:,r]]),1); rj+=abs(b)>cv*se; ln+=2*cv*se
            row+=[rj/Rc]; LN=[ln/Rc]
            for (T,a),gg in zip(TT,g):
                t,B=t_group(T,y,[x,Wx],gg); row.append(np.mean(abs(t)>cr)); LN.append(np.mean(2*cr*B.std(0,ddof=1)/3))
            out+=row+(LN if th==0 else [])
        print(f"{site}|{nm}|{cf}|"+"|".join(f"{v:.3f}" for v in out),flush=True)
