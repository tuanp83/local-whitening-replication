"""Application with the filter of Section 2 for a map that excludes the sea and lakes of more than 3,000 km2: the predecessors of a site are the q with the shortest paths over land, at most 20 spacings long.
data/path_ratio.npy has the ratio of the length of the shortest path over land to the straight line (geo_path.py). Everything else is as in app5 (one direction, order of app4)."""
src=open('app8_water.py').read().split("WA=np.load")[0].replace("for i in np.argsort(key):","for i in np.argsort(key):").replace("J=J[np.argsort(D[i,J],kind='stable')[:q]]","J=J[np.argsort((D*PR)[i,J],kind='stable')[:q]]").replace("if sc*unit>rho: continue","if (D*PR)[i,J].max()*unit>rho: continue").replace("D=dist(S);","D=dist(S); PR=WA;").replace("&(WA[i]<=c)","&np.isfinite(PR[i])"); exec(src)
PA=np.load('../data/path_ratio.npy').astype(float); res=[];sh=[];ke=[];b0=[]
for v,k in KH.items():
    x=A[:,h.index(v)]; ok=~np.isnan(x+y); n=ok.sum(); W=M[np.ix_(ok,ok)]; D=gd(ll[ok]); D0=D+np.eye(n)*9e9; iso=np.where(W.sum(1)==0)[0]; W[iso,D0[iso].argmin(1)]=1; W=W/W.sum(1,keepdims=True); X,Y,S=z(x[ok]),z(y[ok]),Pj[ok]; WX=W@X; S=S-S.min(0); S=S/S.max(); pr=PA[np.ix_(ok,ok)]; T0,a0=local_whitener(S,QK[k],k,16.,AN[0]); t0=T0.toarray()
    for P0,out in ((np.ones_like(pr),b0),(pr,res)):
        T,a=whitener(S,QK[k],k,P0,0); g=blocks(S[a],3); r=[]
        if out is b0: assert len(a)==len(a0) and abs(T-t0).max()<1e-6*abs(t0).max()
        else: ke.append(len(a)); B0=np.zeros((n,n),bool); B0[a0]=t0!=0; B1=np.zeros((n,n),bool); B1[a]=T!=0; c=np.intersect1d(a,a0); sh.append((B0[c]!=B1[c]).any(1).mean())
        for XX in ([X],[WX,X],[X,WX]): B=t_group(csr_matrix(T),Y,XX,g)[1]; r+=[B.mean(),cr*B.std(ddof=1)/3]
        out.append(r)
r,q=np.array(res),np.array(b0); nm=list(KH); sg=abs(r[:,::2])>r[:,1::2]; s0=abs(q[:,::2])>q[:,1::2]; ch=abs(r-q)[:,::2]
print("median share of sites whose predecessors change",f"{np.median(sh):.3f}","median sites kept",np.median(ke)); print("significant (own only, own, neighbour): straight line",s0.sum(0),"path over land",sg.sum(0)); print("median and largest change",np.median(ch,0).round(3),ch.max(0).round(3),"median half-length",np.median(r[:,1::2],0).round(3)); print("neighbour significant",[nm[i] for i in np.where(sg[:,2])[0]]); print("own only lost, gained",[nm[i] for i in np.where(s0[:,0]&~sg[:,0])[0]],[nm[i] for i in np.where(~s0[:,0]&sg[:,0])[0]])
print("characteristic|estimate and half-length own only, own, neighbour"); [print(nm[i],*r[i].round(3),sep="|") for i in range(len(nm))]
