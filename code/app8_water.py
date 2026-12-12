"""Application: filters that do not reach across open water (sea or a lake of more than 3,000 km2). data/water_km.npy has the length in km of the part of the straight line between two
centroids that lies over water (geo_water.py, Natural Earth 1:10m; pairs up to 900 km). The predecessors of a site are the q nearest among those separated from it by at most c km of water;
everything else is as in app5 (one direction, order of app4)."""
src=open('app5_extensions.py').read().split('R=[]; lat=ll')[0]; exec(src)
def whitener(S,q,k,WA,c,Lam=16.,angle=.5773,rho=20.):
    n=len(S); unit=n**.5/(S.max(0)-S.min(0)).max(); key=S@np.array([np.cos(angle),np.sin(angle)]); rk=np.argsort(np.argsort(key)); D=dist(S); pw=[a for a in itertools.product(range(k+1),repeat=2) if sum(a)<=k]; pw.sort(key=sum); p=len(pw); T=[];keep=[]
    for i in np.argsort(key):
        J=np.where((rk<rk[i])&(WA[i]<=c))[0]
        if len(J)<q: continue
        J=J[np.argsort(D[i,J],kind='stable')[:q]]; E=S[J]-S[i]; sc=D[i,J].max()
        if sc*unit>rho: continue
        E=E/sc; V=-dist(E)/2; np.fill_diagonal(V,0); g=-np.hypot(*E.T)/2; F=np.column_stack([np.prod(E**np.array(a),axis=1) for a in pw]); f=np.zeros(p); f[0]=1
        l=np.linalg.solve(np.block([[V,F],[F.T,np.zeros((p,p))]]),np.r_[g,f])[:q]
        if abs(l).sum()>Lam: continue
        v=(l@V@l-2*l@g)*sc; t=np.zeros(n); t[i]=1; t[J]=-l; T.append(t/v**.5); keep.append(i)
    return np.array(T),np.array(keep)
WA=np.load('../data/water_km.npy'); CS=(1e9,100.,50.,25.,0.); out={c:[] for c in CS}; sh={c:[] for c in CS}; ke={c:[] for c in CS}
for v,k in KH.items():
    x=A[:,h.index(v)]; ok=~np.isnan(x+y); n=ok.sum(); W=M[np.ix_(ok,ok)]; D=gd(ll[ok]); D0=D+np.eye(n)*9e9; iso=np.where(W.sum(1)==0)[0]; W[iso,D0[iso].argmin(1)]=1; W=W/W.sum(1,keepdims=True); X,Y,S=z(x[ok]),z(y[ok]),Pj[ok]; WX=W@X; S=S-S.min(0); S=S/S.max(); wa=WA[np.ix_(ok,ok)]; T0,a0=local_whitener(S,QK[k],k,16.,AN[0]); t0=T0.toarray(); mx=np.where(t0!=0,wa[a0],0).max(1)
    for c in CS:
        T,a=whitener(S,QK[k],k,wa,c); g=blocks(S[a],3); r=[]
        if c>1e8: assert len(a)==len(a0) and abs(T-t0).max()<1e-6*abs(t0).max(),abs(T-t0).max()
        for XX in ([X],[WX,X],[X,WX]): B=t_group(csr_matrix(T),Y,XX,g)[1]; r+=[B.mean(),cr*B.std(ddof=1)/3]
        out[c].append(r); sh[c].append((mx>c).mean()); ke[c].append(len(a))
b0=np.array(out[1e9]); nm=list(KH); print("bound km|median share of sites whose original predecessors violate it|median sites kept|significant: own only, own, neighbour|median change|max change|median half-length|neighbour significant|own only lost|own only gained")
for c in CS:
    r=np.array(out[c]); sg=abs(r[:,::2])>r[:,1::2]; s0=abs(b0[:,::2])>b0[:,1::2]; ch=abs(r-b0)[:,::2]
    print(c,f"{np.median(sh[c]):.3f}",np.median(ke[c]),sg.sum(0),np.median(ch,0).round(3),ch.max(0).round(3),np.median(r[:,1::2],0).round(3),[nm[i] for i in np.where(sg[:,2])[0]],[nm[i] for i in np.where(s0[:,0]&~sg[:,0])[0]],[nm[i] for i in np.where(~s0[:,0]&sg[:,0])[0]],sep="|",flush=True)
