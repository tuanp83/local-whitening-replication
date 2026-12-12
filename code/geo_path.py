"""Length of the shortest path over land between commuting-zone centroids relative to the straight line, when the map excludes the sea and lakes of more than 3,000 km2; needs geopandas and shapely>=2.
Paths run on a grid of 10 km with steps to all points up to 3 cells away (error of at most about one per cent); the ratio is one if the straight line crosses no water (data/water_km.npy). Pairs up to 900 km.
usage: geo_path.py ne_10m_land.shp ne_10m_lakes.shp latlon.npy ../data/water_km.npy ../data/path_ratio.npy (inputs as in geo_water.py)"""
import sys, numpy as np, geopandas as gpd, shapely
from math import gcd
from shapely.geometry import box
from shapely.ops import unary_union
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
fl,fk,LL,wf,out=sys.argv[1:6]; P='EPSG:5070'; bb=box(-130,22,-64,52)
land=unary_union(gpd.read_file(fl).clip(bb).to_crs(P).geometry.buffer(0)); lk=gpd.read_file(fk).clip(bb).to_crs(P); big=lk[lk.area/1e6>3000]; dry=land.difference(unary_union(big.geometry.buffer(0))).simplify(1500).buffer(0)
ll=np.load(LL); pts=gpd.GeoSeries(gpd.points_from_xy(ll[:,1],ll[:,0]),crs=4326).to_crs(P); xy=np.column_stack([pts.x,pts.y]); n=len(xy); WA=np.load(wf); D=np.hypot(*(xy[:,None]-xy[None]).transpose(2,0,1))
f=2500.; x0,y0=xy.min(0)-4e5; nx,ny=((xy.max(0)+4e5-[x0,y0])//f).astype(int)+1; ras=np.zeros((ny,nx),bool)
for a in range(0,ny,100):
    for b in range(0,nx,100):
        yy,xx=np.mgrid[a:min(a+100,ny),b:min(b+100,nx)]; c=shapely.intersection(dry,box(x0+b*f-f,y0+a*f-f,x0+(b+101)*f,y0+(a+101)*f)); shapely.prepare(c); ras[yy,xx]=shapely.intersects_xy(c,x0+xx*f,y0+yy*f)
s=4; G=ras[::s,::s]; id=-np.ones(G.shape,int); id[G]=np.arange(G.sum()); m=G.sum(); I=[];J=[];V=[]
for dy in range(-3,4):
    for dx in range(-3,4):
        if gcd(dy,dx)!=1 or (dy,dx)<(0,0): continue
        iy,ix=np.where(G); ky,kx=iy+dy,ix+dx; ok=(ky>=0)&(ky<G.shape[0])&(kx>=0)&(kx<G.shape[1]); iy,ix,ky,kx=(v[ok] for v in (iy,ix,ky,kx)); ok=G[ky,kx]
        for t in np.linspace(0,1,13)[1:-1]: ok&=ras[np.rint(s*(iy+t*dy)).astype(int),np.rint(s*(ix+t*dx)).astype(int)]
        I.append(id[iy[ok],ix[ok]]); J.append(id[ky[ok],kx[ok]]); V.append(np.full(ok.sum(),np.hypot(dy,dx)*f*s))
gy,gx=np.where(G); gp=np.column_stack([x0+gx*s*f,y0+gy*s*f])
for i in range(n):
    d=np.hypot(*(gp-xy[i]).T); c=np.where(d<2e4)[0]; c=c if len(c) else np.argsort(d)[:4]; I.append(np.full(len(c),m+i)); J.append(c); V.append(d[c])
A=coo_matrix((np.concatenate(V),(np.concatenate(I),np.concatenate(J))),shape=(m+n,m+n)).tocsr(); R=np.ones((n,n))
for i in range(n):
    j=np.where((WA[i]>0)&(D[i]<9e5))[0]
    if len(j): R[i,j]=np.maximum(dijkstra(A,directed=False,indices=m+i,limit=6e6)[m+j]/D[i,j],1)
R[D>=9e5]=np.inf; np.fill_diagonal(R,1); R=np.maximum(R,R.T); np.save(out,R.astype(np.float32)); q=R[np.isfinite(R)&(WA>0)]; print('nodes',m,'ratio where water is crossed: quantiles',np.quantile(q,[.5,.9,.99,1]).round(2),'unreachable',(~np.isfinite(R)&(D<9e5)).sum())
