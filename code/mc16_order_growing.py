"""Choice of the order when the confounder grows with n (Section 4.3): y=m+u, m=M_n g with g=sin(6 s1+1)cos(5 s2) and M_n=c n, x=g/2+LBM, u LBM, square lattices, orders 2, 3, 4.
The relative size of the bias, Delta_k=n^(1/2) lambda_n^-(k+1) M_n/tau_n, with tau_n=lambda_n^(-1/2), then grows like n^(1/4) for k=2 and falls like n^(-1/4) for k=3. Frequency of the chosen order and size of the block t test of the regression on x."""
import numpy as np
from designs import *; from order import *
from scipy import stats
print("n|root mean square of the filtered confounder times n^(1/2), k=2,3,4|share of k-hat=2,3,4|rejection rate k=2, k=3, k-hat|replications")
for m,R in ((16,2000),(24,2000),(32,2000),(48,1000),(64,500)):
    S=grid(m,2)[0]; n=m*m; o=Order(S,ks=(2,3,4),B=2000); rng=np.random.default_rng([16,m]); L=cholesky(lbm_cov(S+1)+1e-10*np.eye(n),lower=True); x=L@rng.normal(size=(n,R)); u=L@rng.normal(size=(n,R))
    g=(np.sin(6*S[:,0]+1)*np.cos(5*S[:,1]))[:,None]; M=.004*m**2*g; De=[n**.5*np.sqrt(np.mean((o.T[k]@M)**2)) for k in (2,3,4)]; x=x+g/2; y=M+u; kh=o.choose(y,x); c=stats.t.ppf(.975,8)
    t=np.stack([t_group(o.T[k],y,[x],o.g[k])[0] for k in (2,3,4)]); print(n,*[f"{v:.3g}" for v in De],*[f"{np.mean(kh==k):.3f}" for k in (2,3,4)],*[f"{np.mean(abs(v)>c):.3f}" for v in (t[0],t[1],t[kh-2,np.arange(R)])],R,sep="|",flush=True)
