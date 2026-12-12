"""Ranges of the rejection rates in results/mc7_*.txt quoted in the paper."""
import numpy as np
D=[]
for f in ("cz","lattice","uniform"):
    for l in open(f"../results/mc7_{f}.txt"):
        if l[0]!="#" and not l.startswith("site"): q=l.strip().split("|"); D.append((f,*q[1:5],np.array([float(z) for z in q[5:]])))
print(len(D),"designs")
for nm,c in (("no confounder",lambda d:d[2]=="none"),)+tuple((s,(lambda d,s=s:d[2]==s)) for s in ("w=3","w=6","w=9","w=12","r=0.2","r=0.1","h=0.2","h=0.1")):
    for s in ("cz","lattice","uniform"):
        Z=np.array([d[5][:7] for d in D if d[0]==s and c(d)])
        if len(Z): print(f"{nm:14s}{s:8s}{len(Z):3d} max k1..k4 rule, x-only, kmin=1",*(f"{z:.3f}" for z in Z.max(0)),"| min",*(f"{z:.3f}" for z in Z.min(0)),"| mean rule %.3f"%Z[:,4].mean())
print("rule above .075 or below .035"); [print(*d[:5],d[5][:7].round(3),"share",d[5][17:].round(2)) for d in D if not .035<=d[5][4]<=.075]

Z=np.array([d[5][:7] for d in D]); amp=np.array([d[3]+d[4] for d in D]); print("share of designs with rejection rate above .075, k=1..4, rule, x-only, kmin=1:",(Z>.075).mean(0).round(3)," above .10:",(Z>.10).mean(0).round(3))
for s in ("cz","lattice","uniform"): m=np.array([d[0]==s for d in D]); print(s,m.sum(),"above .10:",(Z[m]>.10).sum(0),"max",Z[m].max(0))
Y=np.array([[*d[5][7:12],*d[5][12:17]] for d in D]); print("power and length, no confounder: k=2 vs rule"); [print(d[0],d[1],"length k2 %.3f rule %.3f power k2 %.3f rule %.3f"%(d[5][8],d[5][11],d[5][13],d[5][16])) for d in D if d[2]=="none"]

from collections import Counter
print("rule above .10:",Counter((d[0],d[2]) for d in D if d[5][4]>.1))
rd=lambda f:[l.strip().split("|") for l in open("../results/"+f) if l[0]!="#"]; v=[]; m=0
for s in ("cz","lattice","uniform"):
    A={(d[1],d[2]):d[5] for d in D if d[0]==s and d[3] in "03"}
    for q in rd(f"mc6_{s}.txt")+rd(f"mc6b_{s}.txt"):
        a=A[q[1],{"0":"none"}.get(q[2],q[2] if "=" in q[2] else "w="+q[2])]; m+=1
        if a[4]<=.1 and float(q[9])<=.1: v.append(a[11]/float(q[10]))
print("length of local whitening with k-hat / GLS with degree 8, designs with both sizes at most .10:",len(v),"of",m,"min %.2f median %.2f max %.2f"%(min(v),np.median(v),max(v)))
from designs import *
for s in ("cz","lattice 1024","uniform 2025"):
    S,W=sites(s,np.random.default_rng([7707,len(s)])); T,a=local_whitener(S,42,4,16.); C=T.tocoo(); far=np.zeros(T.shape[0]); np.maximum.at(far,C.row,np.sqrt(((S[C.col]-S[a][C.row])**2).sum(1))); print(s,"half period for w=12 / median distance to the farthest predecessor, k=4: %.1f"%(np.pi/12/np.median(far)))
