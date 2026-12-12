"""Rule for the order of the filter with marginal critical values (as in order.py) and with simultaneous ones: the six statistics at k=2 (two variables, P=6,8,10) jointly exceed
their critical values with probability .05 for independent Levy-Brownian x and y. Frequency of k-hat=2, size at theta=0 and length. usage: mc10_rule.py site R"""
import sys
from order import *; from designs import *; from scipy import stats
site,R=sys.argv[1],int(sys.argv[2]); rng=np.random.default_rng([1010,len(site)]); S,W=sites(site,rng); n=len(S); cr=stats.t.ppf(.975,8); KS=(2,3,4); o=Order(S,ks=KS); B=4000
Z=cholesky(lbm_cov(S+1)+1e-10*np.eye(n),lower=True)@np.random.default_rng(6).normal(size=(n,B)); cs={}; target=1-.95**.5
for k in KS:
    s=o.stat(k,Z); rk=1-(np.argsort(np.argsort(s,1),1)+1)/(B+1); lv=np.quantile(rk.min(0),target); cs[k]=np.quantile(s,1-lv,axis=1); print("#",site,"k",k,"level of each statistic",round(lv,4),flush=True)
def choose(cv,*X):
    out=np.full(X[0].shape[1],4)
    for k in (3,2): out[np.all([(o.stat(k,x)<=cv[k][:,None]).all(0) for x in X],0)]=k
    return out
c=S.max(0)*np.array([.4,.35]); D=[("none",0*S[:,:1])]+[(f"w={w}",np.sin(w*S[:,:1])*np.cos(2*w/3*S[:,1:2])) for w in (3,6,9,12)]+[(f"r={r}",np.exp(-((S-c)**2).sum(1)/(2*r*r))[:,None]) for r in (.2,.1)]+[(f"h={h}",np.tanh((.8*(S[:,:1]-c[0])+.6*(S[:,1:2]-c[1]))/h)) for h in (.2,.1)]
print("site|law|shape|ax|ay|share k=2: marginal|simultaneous|size: marginal|simultaneous|length: marginal|simultaneous|k=2")
for nm,F in laws(S).items():
    x0,u0=draw(F,R,rng),draw(F,R,rng)
    for sh,f in D:
        for ax,ay in (((0,0),) if sh=="none" else ((3,3),(1,9),(9,1))):
            x=x0+ax*f; Wx=W@x; y=u0+ay*f; t={};ln={}
            for k in KS: t[k],Bk=t_group(o.T[k],y,[x,Wx],o.g[k]); ln[k]=2*cr*Bk.std(0,ddof=1)/3
            T,L=np.array([t[k] for k in KS]),np.array([ln[k] for k in KS]); a,b=choose(o.cv,y,x),choose(cs,y,x); i=np.arange(R); v=[np.mean(a==2),np.mean(b==2),np.mean(abs(T[a-2,i])>cr),np.mean(abs(T[b-2,i])>cr),L[a-2,i].mean(),L[b-2,i].mean(),L[0].mean()]; print(f"{site}|{nm}|{sh}|{ax}|{ay}|"+"|".join(f"{q:.4f}" for q in v),flush=True)
