"""Length in km of open water (sea, or a lake of more than 3,000 km2) on the straight line between any two commuting-zone centroids up to 900 km apart; needs geopandas and shapely>=2.
Inputs: Natural Earth 1:10m layers ne_10m_land and ne_10m_lakes (naturalearthdata.com, public domain) and an n x 2 array of latitude and longitude in degrees, in the order of the data file.
The array is written by: python3 -c "import numpy as np; from app_tailap_MW import ll; np.save('latlon.npy',np.degrees(ll))"
usage: geo_water.py ne_10m_land.shp ne_10m_lakes.shp latlon.npy ../data/water_km.npy"""
import sys, numpy as np, geopandas as gpd, shapely
from shapely.geometry import box
from shapely.ops import unary_union
fl,fk,LL,out=sys.argv[1:5]; P='EPSG:5070'; bb=box(-130,22,-64,52)
land=unary_union(gpd.read_file(fl).clip(bb).to_crs(P).geometry.buffer(0)); lk=gpd.read_file(fk).clip(bb).to_crs(P); big=lk[lk.area/1e6>3000]
water=unary_union([unary_union(big.geometry.buffer(0)),box(-3e6,0,3e6,3.6e6).difference(land)]); water=shapely.intersection(water.simplify(1500).buffer(0),shapely.convex_hull(land).buffer(3e5))
ll=np.load(LL); pts=gpd.GeoSeries(gpd.points_from_xy(ll[:,1],ll[:,0]),crs=4326).to_crs(P); xy=np.column_stack([pts.x,pts.y]); n=len(xy); d=np.hypot(*(xy[:,None]-xy[None]).transpose(2,0,1)); i,j=np.where(np.triu(d<9e5,1)); L=shapely.linestrings(np.stack([xy[i],xy[j]],1)); tr=shapely.STRtree(L); acc=np.zeros(len(L))
for x in range(-25,25):
    for yy in range(34):
        for c in shapely.get_parts(shapely.intersection(water,box(x*1e5,yy*1e5,x*1e5+1e5,yy*1e5+1e5))):
            if c.area>0: q=tr.query(c,predicate='intersects'); acc[q]+=shapely.length(shapely.intersection(L[q],c))
W=np.zeros((n,n)); W[i,j]=acc; np.save(out,(W+W.T)/1e3)
