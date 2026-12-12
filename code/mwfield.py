"""Covariance, pinned at the origin, of the spatial unit root field driven by B with covariance exp(-|v|/phi) (Example 1(f), nu=1/2)."""
import numpy as np
from lib import dist
from scipy.special import ellipe
from scipy.interpolate import CubicSpline
def mwB(S,phi):
    z,w=np.polynomial.legendre.leggauss(120); z=(z+1)/2; w=w/2; rr=np.linspace(0,2.,4001); M=lambda r,v:(2/np.pi)*(r+v)*ellipe(np.minimum(4*r*v/np.maximum(r+v,1e-300)**2,1))*v*np.exp(-v/phi)/phi**2
    q=lambda r,e:np.sum(w*4*z**3*M(r,r+e*z**4)*abs(e))
    G=np.array([2*phi if r==0 else q(r,-r)+sum(np.sum(w*M(r,np.maximum(r+c+(d-c)*z,0))*(d-c)) for c,d in ((phi,4*phi),(4*phi,12*phi),(12*phi,45*phi)))+q(r,phi) for r in rr]); G-=2*phi
    g=CubicSpline(rr,G); D=dist(S); np.fill_diagonal(D,0); r=np.sqrt((S**2).sum(1)); return .5*(g(r)[:,None]+g(r)[None]-g(D))
