"""Bias of the regression on x alone given x, k=1, square lattices: confounder 3 sin(3 s1)cos(2 s2) of Table 1 in x and y, stochastic parts fractional fields with exponent H that are independent of it (Section 5.3).
For every n, relative to the standard error: the systematic part, from mu and m, and the standard deviation over draws of x of the part due to the stochastic component of x (exact moments, no simulation)."""
import numpy as np
from designs import *; from lw import *
from scipy.spatial.distance import cdist
print("H|n|systematic part|standard deviation of the remaining part")
for H in (.5,.75):
    R=[]
    for m in (16,32,48,64,90):
        S=grid(m,2)[0]; n=m*m; Z=S*m; T,a=local_whitener(S,12,1,16.); O=T@(T@(-.5*cdist(Z,Z)**(2*H)).T).T; tm=T@(3*np.sin(3*S[:,0])*np.cos(2*S[:,1])); s=m**-H; ups=tm/s
        V=(O*O).sum()+ups@O@ups; B=[abs(ups@tm)/(s*V**.5),(tm@O@tm)**.5/(s*V**.5)]; R.append([n]+B); print(H,n,*[f"{v:.4g}" for v in B],sep="|",flush=True)
    R=np.log(R); print("   slopes in n:",*[(np.diff(R[:,j])/np.diff(R[:,0])).round(2) for j in (1,2)])
