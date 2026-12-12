"""Counts quoted in Section 6 from app1.txt, and block estimates for the fraction of Black residents (own effect, k=2)."""
import numpy as np, csv
from lw import *; from app_tailap_MW import A,h,y
R=[l.strip().split("|") for l in open("../results/app1.txt") if l[0]!="#"]; V=np.array([[float(z) for z in q[2:]] for q in R])
o,ho,eg,hg,e,hh,own=V[:,16],V[:,17],V[:,18],V[:,19],V[:,22],V[:,23],V[:,14]; s=abs(o)>ho
print("neighbour significant OLS",s.sum(),"GLS",(abs(eg)>hg).sum(),"LW",(abs(e)>hh).sum())
print("LW interval excludes OLS estimate, among significant OLS:",(s&(abs(e-o)>hh)).sum(),"of",s.sum())
print("LW interval contains 0.2 or -0.2:",((abs(e-.2)<hh)|(abs(e+.2)<hh)).sum(),"of",len(V))
P={int(float(q[0])):list(map(float,q[2:4])) for q in csv.reader(open('../data/Chetty_Data_proj.csv'))}; Pj=np.array([P[c] for c in A[:,0].astype(int)])
x=A[:,h.index("FracBlack")]; ok=~np.isnan(x+y); z=lambda a:((a-a.mean())/a.std(ddof=1))[:,None]; S=Pj[ok]; T,a=local_whitener(S,20,2,16.)
t,B=t_group(T,z(y[ok]),[z(x[ok])],blocks(S[a],3)); print("FracBlack blocks",B.ravel().round(2),"mean",B.mean().round(2),"pooled",fit_scores(T,z(y[ok]),[z(x[ok])])[0].round(2))
