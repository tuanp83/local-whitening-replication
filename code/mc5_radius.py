"""Largest distance to a predecessor, in units of z, for every site design used in the paper, and number of sites that rho=20 drops.
Simulation designs are rebuilt with the seeds of mc1_main.py, mc2_rate.py and mc3_first_diff.py. mc4, app1 and app2 are run in full."""
import numpy as np, io, contextlib, runpy, sys
from designs import *
import lw
def report(nm):
    L=lw.local_whitener.log; print(f"{nm}: filters {len(L)}, largest radius {max(l[4] for l in L):.1f} (q={max(L,key=lambda l:l[4])[2]}), sites dropped by rho {sum(l[5] for l in L)}",flush=True); L.clear()
for site in ("cz","lattice 1024","uniform 2025"):
    S,_=sites(site,np.random.default_rng([2026,len(site),sum(map(ord,site))])); [local_whitener(S,q,k,16.) for k,q in ((0,12),(1,12),(2,20))]; report("mc1 "+site)
for m in (16,32,64,90): [local_whitener(grid(m,2)[0],q,k,16.) for k,q in ((0,12),(1,12),(2,20))]
report("mc2")
for d,m,ks in ((1,1000,((0,4),(1,6),(2,8))),(3,12,((0,16),(1,16),(2,40)))): [local_whitener(grid(m,d)[0],q,k,16.) for k,q in ks]; report(f"mc3 d={d}")
for f in ("app1_mobility","app2_sensitivity","mc4_efficiency"):
    b=io.StringIO()
    with contextlib.redirect_stdout(b): runpy.run_path(f+".py",run_name="__main__")
    report(f); old=open(f"../results/{f.split('_mob')[0]}.txt").read(); print("   output identical:",b.getvalue().strip()==old.strip(),flush=True)
