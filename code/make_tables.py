import numpy as np,re
K="../results/"; P="../tables/"; w=lambda f,s:open(P+f,"w").write(s)
S=[("cz","Commuting zones, $n=722$"),("lattice","Square lattice, $n=1{,}024$"),("uniform","Uniform sites, $n=2{,}025$")]
L={"LBM":"LBM","LBM, locally averaged":"LBM, locally averaged","LBM, anisotropic":"LBM, anisotropic","Fractional, H=0.75":"Fractional, $H=0.75$","Local to unity, c=20":"Local to unity","LBM plus noise":"LBM plus noise"}
D={}
for s,_ in S:
    for l in open(K+f"mc1_{s}.txt"):
        if l[0]=="#": continue
        q=l.strip().split("|"); D[s,q[1],int(q[2])]=np.array([float(v) for v in q[3:]])
# columns of D: size (GLS,k=0,1,2), interval length (4), power (4)
a=[];b=[]
for i,(s,t) in enumerate(S):
    for o in (a,b):
        if i:o.append(r"\addlinespace")
        o.append(r"\multicolumn{9}{l}{\emph{"+t+r"}}\\")
    for k,v in L.items():
        x,y=D[s,k,0],D[s,k,1]; a.append(r"\quad "+v+" & "+" & ".join(f"{z:.3f}" for z in (*x[:4],*y[:4]))+r"\\")
        b.append(r"\quad "+v+" & "+" & ".join(f"{z:.2f}" for z in (*x[4:8],*x[8:12]))+r"\\")
w("tab_size.tex","\n".join(a)); w("tab_power.tex","\n".join(b))
A=lambda j,cf:np.array([D[s,k,cf][j] for s,_ in S for k in L]); rg=lambda v:(100*v.min(),100*v.max())
for j,m in enumerate(("GLS","k0","k1","k2")): print(m,"no conf %.1f-%.1f  conf %.1f-%.1f"%(*rg(A(j,0)),*rg(A(j,1))))
for s,_ in S: print(s,"len ratio k1/GLS,k2/GLS",[(k,np.round(D[s,k,0][6:8]/D[s,k,0][4],3).tolist()) for k in L])
o=[]
for i,(nm,t) in enumerate((("LBM","LBM"),("Fractional, H=0.75","Fractional field, $H=0.75$"))):
    if i:o.append(r"\addlinespace")
    o.append(r"\multicolumn{9}{l}{\emph{"+t+r"}}\\")
    for l in open(K+"mc2_rate.txt"):
        q=l.strip().split("|")
        if q[0]==nm: v=[float(z) for z in q[2:]]; o.append(r"\quad "+f"{int(q[1]):,}".replace(",","{,}")+" & "+" & ".join(f"{z:.2f}".replace("-0.00","0.00").replace("-","$-$") for z in v[::2]+v[1::2])+r"\\")
w("tab_rate.tex","\n".join(o))
o=[];E={}
for l in open(K+"mc3.txt"):
    m=re.match(r"d=(\d) n=(\d+) (\S+) conf=(\d) .*\[(.*)\]",l)
    if m: E[m[1],m[2],m[3],m[4]]=[float(z) for z in m[5].split(",")]
for i,(d,n,t) in enumerate((("1","1000","Line, $n=1{,}000$"),("3","1728","Cubic lattice, $n=1{,}728$"))):
    if i:o.append(r"\addlinespace")
    o.append(r"\multicolumn{7}{l}{\emph{"+t+r"}}\\")
    for k,v in (("LBM","LBM"),("averaged","LBM, locally averaged"),("H=.75","Fractional, $H=0.75$")): o.append(r"\quad "+v+" & "+" & ".join(f"{z:.3f}" for z in E[d,n,k,"0"]+E[d,n,k,"1"])+r"\\")
w("tab_dim.tex","\n".join(o))
N=dict(FracBlack="Fraction Black residents",RacSeg="Racial segregation",SegPov25="Segregation of poverty",FracCom15="Commute below 15 minutes",HIPC="Mean household income",Gini="Gini coefficient",IncSh1="Top 1 per cent income share",TSR="Student--teacher ratio",TSPerc="Test scores (income adjusted)",HSDrop="High school dropout rate",SCInd="Social capital index",FracRel="Fraction religious",CrimeR="Violent crime rate",FracSM="Fraction single mothers",FracDiv="Divorce rate",FracMar="Fraction married",LocTR="Local tax rate",ColPC="Colleges per capita",ColTui="College tuition",ColGrad="College graduation rate",ManShare="Manufacturing share",ChImp="Chinese import growth",TLFPR="Teenage labour force part.",MigIRate="Migration inflow",MigORate="Migration outflow",FracFor="Fraction foreign born")
R=[l.strip().split("|") for l in open(K+"app1.txt") if l[0]!="#"]; V=np.array([[float(z) for z in r[2:]] for r in R]); col=(2,6,14,16,18,22)
c=lambda x,h:(f"{x:.2f}".replace("-0.00","0.00").replace("-","$-$"))+f" ({h:.2f})"+("*" if abs(x)>h else r"\phantom{*}")
# columns of local whitening are replaced by those of app4_order.txt, where the order is chosen by the rule of order.py
U=[l.strip().split("|") for l in open(K+"app4_order.txt")]; assert [u[0] for u in U]==[r[0] for r in R]; Z=np.array([[float(z) for z in u[6:]] for u in U]); same=np.array([u[2]=="2" for u in U])
for j,i in ((6,0),(14,2),(22,4)): print("k-hat=2 reproduces app1:",np.abs(V[same][:,j:j+2]-Z[same][:,i:i+2]).max()); V[:,j:j+2]=Z[:,i:i+2]
print("k-hat:",[(u[0],u[2]) for u in U if u[2]!="2"]); e=V[:,22];hh=V[:,23];oo=V[:,16];s_=abs(oo)>V[:,17]
print("neighbour OLS %d GLS %d LW %d"%(s_.sum(),(abs(V[:,18])>V[:,19]).sum(),(abs(e)>hh).sum()),"LW excludes OLS",(s_&(abs(e-oo)>hh)).sum(),"own-only LW %d GLS %d joint own LW %d"%((abs(V[:,6])>V[:,7]).sum(),(abs(V[:,2])>V[:,3]).sum(),(abs(V[:,14])>V[:,15]).sum()),"LW shorter",(V[:,7]<V[:,3]).sum(),"median ratio %.3f"%np.median(V[:,7]/V[:,3]),"median half-lengths nbr OLS %.3f LW %.3f"%(np.median(V[:,17]),np.median(hh)))
for i,p in enumerate((0,3,5,8)):
    q=Z[:,6+4*i:10+4*i]; print("GLS + polynomials of degree",p,"own sig",(abs(q[:,0])>q[:,1]).sum(),"neighbour sig",(abs(q[:,2])>q[:,3]).sum(),[N[u[0]] for u,g in zip(U,abs(q[:,2])>q[:,3]) if g],"median half-lengths %.2f %.2f"%(np.median(q[:,1]),np.median(q[:,3])))
for nm,cc in (("tab_app",col[:3]),("tab_nbr",col[3:])):
    w(nm+".tex","\n".join(N[r[0]]+" & "+" & ".join(c(v[j],v[j+1]) for j in cc)+r"\\" for r,v in zip(R,V)))
    w(nm+"_sum.tex","Number significant & "+" & ".join(str(int((abs(V[:,j])>V[:,j+1]).sum())) for j in cc)+"\\\\\nMedian half-length & "+" & ".join(f"{np.median(V[:,j+1]):.2f}" for j in cc)+r"\\")
# frequency of the confounder: largest rejection rate over three laws, confounder in x and u with factor 3
def rd(f): return [l.strip().split("|") for l in open(K+f) if l[0]!="#" and not l.startswith("site|")]
L3=("LBM","LBM, locally averaged","Fractional, H=0.75"); o=[]
SH=[("none","None"),("w=3","Wave, $w=3$"),("w=6","Wave, $w=6$"),("w=9","Wave, $w=9$"),("w=12","Wave, $w=12$"),("r=0.2","Hill, $r=0.2$"),("r=0.1","Hill, $r=0.1$"),("h=0.2","Ridge, $h=0.2$"),("h=0.1","Ridge, $h=0.1$")]
for i,(st,t) in enumerate(S):
    if i:o.append(r"\addlinespace")
    o.append(r"\multicolumn{11}{l}{\emph{"+t+r"}}\\")
    A7={(q[1],q[2]):[float(z) for z in q[5:]] for q in rd(f"mc7_{st}.txt") if q[3] in "03"}; G={(q[1],{"0":"none"}.get(q[2],q[2] if "=" in q[2] else "w="+q[2])):[float(z) for z in q[3:]] for q in rd(f"mc6_{st}.txt")+rd(f"mc6b_{st}.txt")}
    G18={(q[0],{"0":"none"}.get(q[1],q[1] if "=" in q[1] else "w="+q[1])):[float(z) for z in q[2:]] for q in rd(f"mc18_{st}.txt") if q[0]!="law"}
    for sh,nm in SH:
        a7=np.max([A7[l,sh][:5] for l in L3],0); g=np.max([G[l,sh][::2] for l in L3],0)[[0,2,3]]; g18=np.max([G18[l,sh][::2] for l in L3],0); o.append(r"\quad "+nm+" & "+" & ".join(f"{z:.2f}" for z in (*a7,*g,*g18))+r"\\")
    v_=[(l,sh) for l in L3 for sh,_ in SH if max(A7[l,sh][4],G18[l,sh][2])<=.1]; rr=[G18[q][3]/A7[q][11] for q in v_]
    print(st,"spline K=10 max size",max(G18[q][2] for q in G18),"over shapes where both rule and spline size<=.1: n",len(v_),"length spline/rule median %.2f min %.2f max %.2f"%(np.median(rr),min(rr),max(rr)),"spline size>0.1:",[(q,G18[q][2]) for q in G18 if G18[q][2]>.1],"rule>0.1",[(q,A7[q][4]) for q in A7 if A7[q][4]>.1 and q[0] in L3])
    for l in L3: print(st,l,"length rule / GLS deg 8, LW rule size and GLS deg 8 size <=.1 only:",{sh:round(A7[l,sh][11]/G[l,sh][7],2) for sh,_ in SH if max(A7[l,sh][4],G[l,sh][6])<=.1})
w("tab_freq.tex","\n".join(o))

# extensions (mc8): inference on the filtered data
L8=[l for s in ("cz","lattice","uniform") for l in rd(f"mc8_{s}.txt") if len(l)>20]; V8=np.array([[float(x) for x in l[3:]] for l in L8]); mt=np.array([l[1].startswith("Mat") for l in L8]); assert mt.sum()==6 and len(L8)==42; o=[]
for j,q in ((0,r"One direction"),(1,r"Average, four directions"),(2,r"One direction, $k=1$"),(3,r"Pooled, C-SCPC"),(4,r"Pooled, Bartlett 4"),(5,r"Pooled, Bartlett 8")):
    a,b=V8[~mt],V8[mt]; z=lambda v:f"{v:.3f}"; o.append(q+" & "+" & ".join((z(a[:,j].min()),z(a[:,j].mean()),z(a[:,j].max()),f"{np.median(a[:,6+j]/a[:,6]):.2f}",z(b[:,j].min())+"--"+z(b[:,j].max()),f"{np.median(b[:,6+j]/b[:,6]):.2f}"))+r"\\")
    if j==2: o.append(r"\addlinespace")
w("tab_ext.tex","\n".join(o))

# supplement: further designs (mc11), ranges over the three maps, with and without the confounder
D1={}
for s in ("cz","lattice","uniform"):
    for l in open(K+f"mc11_{s}.txt"):
        q=l.strip().split("|")
        if len(q)>20 and q[0]!="design": D1.setdefault(q[0],[]).append([float(z) for z in q[2:]])
D1={k:np.array(v) for k,v in D1.items()}; assert len(D1)==14 and all(len(v)==6 for v in D1.values())
r_=lambda v:f"{v.min()+1e-9:.3f}--{v.max()+1e-9:.3f}"; o=[]
NM={"A: unit root, B with range .15":"Range 0.15","A: unit root, B with range .05":"Range 0.05","B: Hx=0.75, Hu=0.5":"$H_x=0.75$, $H_u=0.5$","B: Hx=0.5, Hu=0.75":"$H_x=0.5$, $H_u=0.75$","B: Hx=0.75, Hu=0.25":"$H_x=0.75$, $H_u=0.25$","B: Hx=0.25, Hu=0.75":"$H_x=0.25$, $H_u=0.75$","C: exponential innovations":"Exponential","C: t5 innovations":"$t$ with 5 d.f."}
HD={"A":"Unit roots driven by an exponential field","B":"Different exponents of regressor and error","C":"LBM with non-Gaussian innovations","D":"The six laws of Table 1"}; last=""
for k,v in D1.items():
    if k[0]!=last:
        if last:o.append(r"\addlinespace")
        last=k[0]; o.append(r"\multicolumn{7}{l}{\emph{"+HD[last]+r"}}\\")
    o.append(r"\quad "+NM.get(k,L.get(k[3:],k))+" & "+" & ".join((r_(v[:,0]),r_(v[:,1]),r_(v[:,4]),r_(v[:,5]),f"{v[:,6].mean():.2f}",f"{v[:,8].mean():.2f}"))+r"\\")
w("tab_s_designs.tex","\n".join(o)); Z1=np.concatenate(list(D1.values())); print("mc11: designs",len(Z1),"size k2 %s rule %s CRS %s, means %.3f %.3f %.3f"%(r_(Z1[:,1]),r_(Z1[:,4]),r_(Z1[:,5]),*Z1[:,[1,4,5]].mean(0)),"power t minus CRS",r_((Z1[:,6]-Z1[:,8])),"mean %.4f"%(Z1[:,6]-Z1[:,8]).mean(),"abs size diff t-CRS max %.4f"%abs(Z1[:,1]-Z1[:,5]).max())
for c in "ABC": v=np.concatenate([x for k,x in D1.items() if k[0]==c]); print(c,"k1",r_(v[:,0]),"k2",r_(v[:,1]),"k3",r_(v[:,2]),"k4",r_(v[:,3]),"rule",r_(v[:,4]),"length rule/k2 median %.2f %s"%(np.median(v[:,13]/v[:,10]),r_(v[:,13]/v[:,10])),"share k2",r_(v[:,16]),"abs bias/sd k2 max %.2f"%abs(v[:,14]).max())
for k in D1:
    if k[0]=="B": print(k,"power k2 by design",D1[k][:,6],"length k2",D1[k][:,10])
# supplement: largest rejection rate over the 18 designs (six laws, three pairs of factors) per shape and map
o=[]
for i,(st,t) in enumerate(S):
    if i:o.append(r"\addlinespace")
    o.append(r"\multicolumn{7}{l}{\emph{"+t+r"}}\\"); q7=rd(f"mc7_{st}.txt")
    for sh,nm in SH:
        v=np.array([[float(z) for z in q[5:11]] for q in q7 if q[2]==sh]); assert len(v)==(6 if sh=="none" else 18); o.append(r"\quad "+nm+" & "+" & ".join(f"{z:.2f}" for z in v.max(0))+r"\\")
w("tab_s_freq.tex","\n".join(o))
# supplement: variants of the application
o=[]; VN={"baseline":"Baseline","direction 1":r"Direction $1^\circ$","direction 123":r"Direction $123^\circ$","direction 213":r"Direction $213^\circ$","direction 303":r"Direction $303^\circ$","q=15":"$q=15$","q=25":"$q=25$","G=4":"$G=4$","G=16":"$G=16$","k=1, q=12":"$k=1$, $q=12$","k=3, q=30":"$k=3$, $q=30$"}
for l in open(K+"app2_sensitivity.txt"):
    q=l.strip().split("|"); sg=[N[z] for z in re.findall(r"'(\w+)'",q[8])]; o.append(VN[q[0]]+" & "+" & ".join(q[1:4])+" & "+" & ".join(f"{float(z):.2f}" for z in q[4:7])+" & "+(", ".join(sg) or "none")+r"\\")
w("tab_s_variants.tex","\n".join(o))
# supplement: measurement error
o=[]; pr=lambda x:(f"{x:.2f}" if x>0 else "--")
for l in open(K+"app5_extensions34.txt"):  # default orders {3,4}
    q=l.strip().split("|")
    if len(q)>20 and q[0]!="name": z=[float(x) for x in q[4:]]; nu,f0,f1,f2,f3=z[18],z[21],z[22],z[23],z[24]; o.append(N[q[0]]+" & "+" & ".join((f"{nu:.2f}",pr(f0),pr(f1),pr(f2),f"{f3*z[2]:.3f}".replace("-0.000","0.000").replace("-","$-$") if f2>=.85 else "--"))+r"\\")
assert len(o)==26; w("tab_s_error.tex","\n".join(o))
# application: characteristics whose bound on the factor of the neighbour coefficient is at least 0.75
E5={q[0]:float(q[27]) for q in (l.strip().split("|") for l in open(K+"app5_extensions.txt")) if len(q)>20 and q[0]!="name"}; hi=np.array([E5[r[0]]>=.75 for r in R]); sN=lambda j:abs(V[:,j])>V[:,j+1]
print("16 characteristics:",hi.sum(),"neighbour sig OLS GLS LW",[int((sN(j)&hi).sum()) for j in (16,18,22)],"own sig joint LW",int((sN(14)&hi).sum()),"own-only",int((sN(6)&hi).sum()),"LW excludes OLS among OLS-significant",int((hi&s_&(abs(e-oo)>hh)).sum()),"bound min %.2f median %.2f"%(min(E5[r[0]] for r,h_ in zip(R,hi) if h_),np.median([E5[r[0]] for r,h_ in zip(R,hi) if h_])))

# confounders constructed against the test (mc14)
A14={}
for m in (16,32,48,64):
    for l in open(K+f"mc14_{m}.txt"):
        q=l.strip().split("|")
        if q[0].isdigit(): A14[int(q[0]),q[1],int(q[2]),int(q[3])]=[float(z) for z in q[4:]]
o=[]
for n in (256,1024,2304,4096):
    c_=[]
    c_+=[f"{A14[n,'H=2',1,1][1]:.2f}",f"{A14[n,'H=2',1,1][0]:.3f}"]
    for u,k in (("H=2",2),("H=2",3)): c_+=[f"{A14[n,u,k,1][1]:.2f}",f"{A14[n,u,k,0][0]:.3f}",f"{A14[n,u,k,1][0]:.3f}",f"{A14[n,u,k,3][0]:.3f}"]
    c_+=[f"{A14[n,'H=1/2',1,1][1]:.2f}",f"{A14[n,'H=1/2',1,1][0]:.3f}"]
    o.append(f"{n:,}".replace(",","{,}")+" & "+" & ".join(c_)+r"\\")
w("tab_adv.tex","\n".join(o))
# number of blocks (mc13_blocks), regression on x and Wx and on x alone
MT=["$k=2$, $G=9$","$k=2$, $G=16$","$k=2$, $G=25$","$k=3$, $G=9$","$k=3$, $G=16$","$k=3$, $G=25$"]
def rd13(p):
    X=[];Y=[]
    for st in ("cz","lattice","uniform"):
        for l in open(K+f"{p}_{st}.txt"):
            q=l.strip().split("|")
            if l[0]!="#" and q[0]!="law": X.append([float(z) for z in q[2:]]); Y.append(q[0].startswith("Unit"))
    return np.array(X),np.array(Y)
o=[]
for i,(p,t) in enumerate((("mc13_blocks","Regression on $x$ and $Wx$, test on the neighbour coefficient"),("mc13own_blocks","Regression on $x$ alone"))):
    X,Y=rd13(p); assert len(X)==42 and Y.sum()==6
    if i:o.append(r"\addlinespace")
    o.append(r"\multicolumn{8}{l}{\emph{"+t+r"}}\\")
    for j,mm in enumerate(MT):
        a_,b_=X[~Y],X[Y]; z=lambda v:f"{v:.3f}"; o.append(r"\quad "+mm+" & "+" & ".join((z(a_[:,j].min()),z(a_[:,j].mean()),z(a_[:,j].max()),f"{np.median(a_[:,6+j]/a_[:,6]):.2f}",f"{a_[:,12+j].mean():.2f}",z(b_[:,j].min())+"--"+z(b_[:,j].max()),f"{np.median(b_[:,6+j]/b_[:,6]):.2f}"))+r"\\")
        if j==5: pass
w("tab_s_blocks.tex","\n".join(o))
# regression on x alone with the rule (mc15)
o=[]; D15=[]
for i,(st,t) in enumerate(S):
    if i:o.append(r"\addlinespace")
    o.append(r"\multicolumn{11}{l}{\emph{"+t+r"}}\\"); Q={(q[0],q[1]):[float(z) for z in q[2:]] for q in (l.strip().split("|") for l in open(K+f"mc15_{st}.txt")) if len(q)==15 and q[0]!="law"}
    for nm,lb in {**L,"Unit root, B range .15":"Unit root, range 0.15"}.items(): o.append(r"\quad "+lb+" & "+" & ".join(f"{z:.3f}" for z in Q[nm,"0"][:5]+Q[nm,"1"][:5])+r"\\"); D15+= [(nm,c0,Q[nm,c0]) for c0 in "01"]
w("tab_s_own.tex","\n".join(o))
six=np.array([d[2] for d in D15 if not d[0].startswith("Unit")]); ur=np.array([d[2] for d in D15 if d[0].startswith("Unit")]); print("mc15 six laws size k2 %s k3 %s rule234 %s rule34 %s | unit root k2 %s k3 %s rule234 %s; length rule34/rule234 median %.3f max %.3f"%(*[r_(six[:,j]) for j in (0,1,3,4)],*[r_(ur[:,j]) for j in (0,1,3)],np.median(six[:,9]/six[:,8]),(six[:,9]/six[:,8]).max()))
print("ur cf=1 k2,k3,rule",ur[1::2,[0]],ur[1::2,[1]],ur[1::2,[4]])
# application: orders from {3,4}; neighbour table with four columns
fm=lambda x,h:(f"{x:.2f}".replace("-0.00","0.00").replace("-","$-$"))+f" ({h:.2f})"+("*" if abs(x)>h else r"\phantom{*}")
U6=[l.strip().split("|") for l in open(K+"app6_order3.txt")]; assert [u[0] for u in U6]==[r0[0] for r0 in R]; Z6=np.array([[float(z) for z in u[3:]] for u in U6]); V4=[np.c_[V[:,j],V[:,j+1]] for j in (16,18)]+[Z6[:,4:6]]+[np.c_[V[:,22],V[:,23]]]  # OLS, GLS, LW {3,4} (default), LW {2,3,4}
w("tab_nbr.tex","\n".join(N[r0[0]]+" & "+" & ".join(fm(*x[i]) for x in V4)+r"\\" for i,r0 in enumerate(R)))
w("tab_nbr_sum.tex","Number significant & "+" & ".join(str(int((abs(x[:,0])>x[:,1]).sum())) for x in V4)+"\\\\\nMedian half-length & "+" & ".join(f"{np.median(x[:,1]):.3f}" for x in V4)+r"\\")
OW=[np.c_[V[:,2],V[:,3]],Z6[:,0:2],np.c_[V[:,6],V[:,7]],Z6[:,2:4],np.c_[V[:,14],V[:,15]]]  # GLS, LW {3,4}, LW {2,3,4}; own only, then with neighbours
w("tab_app.tex","\n".join(N[r0[0]]+" & "+" & ".join(fm(*x[i]) for x in OW)+r"\\" for i,r0 in enumerate(R)))
w("tab_app_sum.tex","Number significant & "+" & ".join(str(int((abs(x[:,0])>x[:,1]).sum())) for x in OW)+"\\\\\nMedian half-length & "+" & ".join(f"{np.median(x[:,1]):.2f}" for x in OW)+r"\\")
print("order {3,4}: k-hat",{u[2] for u in U6},"max change of neighbour coefficient",abs(Z6[:,4]-V[:,22]).max().round(2),"median",np.median(abs(Z6[:,4]-V[:,22])).round(3),"own lost",[N[r0[0]] for r0,a,b in zip(R,OW[1],OW[2]) if (abs(a[0])>a[1])!=(abs(b[0])>b[1])])
# Table 2 (mc17): size of GLS (mc1 for the six laws, 1,000 replications; mc17 for the added law) and of local whitening with k=0,1,2 and the default k-hat in {3,4}
L7=dict(L); L7["Unit root, range 0.15"]=r"Unit root, $\Hb=2$"
def rd17(s): return {(q[0],int(q[1])):np.array([float(v) for v in q[2:]]) for q in (l.strip().split("|") for l in open(K+f"mc17_{s}.txt")) if q[0][0]!="#" and q[0]!="law"}
# mc17 columns: size k0 k1 k2 k3 rule avg4 | power .25 k2 rule avg4 | length k2 rule avg4 | share k3 | GLS size power length | sd k2 rule avg4 GLS
E={s:rd17(s) for s,_ in S}; o=[]; allr=[]
for i,(s,t) in enumerate(S):
    if i:o.append(r"\addlinespace")
    o.append(r"\multicolumn{11}{l}{\emph{"+t+r"}}\\")
    for k,v in L7.items():
        row=[]
        for cf in (0,1):
            e=E[s][k,cf]; g=D[s,k,cf][0] if (s,k,cf) in D else e[13]
            row+=[g,e[0],e[1],e[2],e[4]]; allr.append(e[[0,1,2,3,4,5]])
        o.append(r"\quad "+v+" & "+" & ".join(f"{z:.3f}" for z in row)+r"\\")
w("tab_size.tex","\n".join(o)); allr=np.array(allr)
for j,m in enumerate(("k0","k1","k2","k3","rule","avg4")): print("mc17",m,"size %.1f-%.1f mean %.2f"%(100*allr[:,j].min(),100*allr[:,j].max(),100*allr[:,j].mean()))
for s,_ in S: print("mc17",s,"H2: GLS",E[s]["Unit root, range 0.15",0][13],E[s]["Unit root, range 0.15",1][13],"sd ratio rule/k2 (LBM)",round(E[s]["LBM",0][17]/E[s]["LBM",0][16],3),"rule/GLS",round(E[s]["LBM",0][17]/E[s]["LBM",0][19],3),"k2/GLS",round(E[s]["LBM",0][16]/E[s]["LBM",0][19],3),"len rule/GLS",round(E[s]["LBM",0][10]/E[s]["LBM",0][15],3),
  "len ratio rule/k2 over laws",np.round([E[s][k,0][10]/E[s][k,0][9] for k in L7],3).min(),np.round([E[s][k,0][10]/E[s][k,0][9] for k in L7],3).max())

# Table S.13 (mc17): one direction k=3, default k-hat in {3,4}, and averages over four directions of the filters of order k-hat
o=[]
for i,(s_,t) in enumerate(S):
    if i:o.append(r"\addlinespace")
    o.append(r"\multicolumn{7}{l}{\emph{"+t+r"}}\\")
    for k,v in L7.items(): o.append(r"\quad "+v+" & "+" & ".join(f"{z:.3f}" for cf in (0,1) for z in E[s_][k,cf][[3,4,5]])+r"\\")
w("tab_s_avg.tex","\n".join(o))
