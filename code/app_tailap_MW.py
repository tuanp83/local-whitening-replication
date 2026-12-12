"""Checks the port: reproduces OLS/C-SCPC and LBM-GLS/C-SCPC columns of Table 1 in Mueller-Watson (2024)."""
import numpy as np, csv
from cscpc import *
r=list(csv.reader(open('../data/Chetty_Data_contiguousUS.csv',encoding='utf-8-sig'))); h=r[0]; f=lambda s:float(s) if s not in('','NaN') else np.nan
A=np.array([[f(x) if i not in (1,2) else np.nan for i,x in enumerate(q)] for q in r[1:]]); ll=np.radians(A[:,3:5])
def gd(ll):
    a=np.sin((ll[:,None,0]-ll[None,:,0])/2)**2+np.cos(ll[:,None,0])*np.cos(ll[None,:,0])*np.sin((ll[:,None,1]-ll[None,:,1])/2)**2; return 2*np.arcsin(np.sqrt(np.minimum(a,1)))
y=A[:,6]
if __name__=="__main__":
  for v in ("FracBlack","RacSeg","FracCom15","Gini","TLFPR","FracSM","SCInd","ManShare"):
      x=A[:,h.index(v)]; ok=~np.isnan(x+y); D=gd(ll[ok]); D=D/D.max(); z=lambda a:(a-a.mean())/a.std(ddof=1); ys,xs=z(y[ok]),z(x[ok]); C=CSCPC(D); H=lbm_gls(D); o=[]
      for a,b in ((ys,xs),(H@ys,H@xs)):
          bb,se,cv=C(a,b[:,None],0); o.append(f"{bb:.2f} [{bb-cv*se:.2f},{bb+cv*se:.2f}]")
      print(f"{v:10s} n={ok.sum()} q={C.q} OLS {o[0]}  GLS {o[1]}",flush=True)
