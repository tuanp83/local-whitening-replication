"""Figure 1: power curves of nominal 5 per cent tests of theta=0 against theta, LBM error and regressor without a confounder (mc17_{site}.npz).
GLS with the C-SCPC critical value (1,000 replications), local whitening with k=2 and with the default order k-hat in {3,4} (2,000 replications)."""
import numpy as np, matplotlib; matplotlib.use("pdf"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#666666","xtick.color":"#666666","ytick.color":"#666666","axes.labelcolor":"#191919"})
C={"gls":"#257de0","k2":"#f47230","rule":"#00b894"}; LS={"gls":"-.","k2":"--","rule":"-"}; NM={"gls":"GLS, C-SCPC","k2":"LW, $k=2$","rule":r"LW, $\hat k\in\{3,4\}$"}
fig,ax=plt.subplots(1,3,figsize=(6.3,2.3),sharey=True)
for a,(s,t) in zip(ax,(("cz","Commuting zones"),("lattice","Square lattice"),("uniform","Uniform sites"))):
    z=np.load(f"../results/mc17_{s}.npz"); th=z["theta"]
    a.axhline(.05,color="#bbbbbb",lw=.8,zorder=0)
    for k in ("gls","k2","rule"): a.plot(th,z[k],color=C[k],ls=LS[k],lw=1.6,label=NM[k])
    a.set_title(t,fontsize=9,color="#191919"); a.set_xlabel(r"$\theta$"); a.set_xlim(0,.4); a.set_ylim(0,1.02); a.grid(axis="y",color="#eeeeee",lw=.6)
ax[0].set_ylabel("Rejection rate"); ax[2].legend(frameon=False,fontsize=8,loc="lower right",handlelength=2.2)
fig.tight_layout(w_pad=.8); fig.savefig("../tables/fig_power.pdf")
for s in ("cz","lattice","uniform"):
    z=np.load(f"../results/mc17_{s}.npz"); i=list(np.round(z["theta"],3)).index(.25); print(s,"power at .25: GLS %.3f k2 %.3f rule %.3f"%(z["gls"][i],z["k2"][i],z["rule"][i]))
