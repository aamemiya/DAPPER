import dapper as dpr
import dapper.da_methods as da
#from dapper.mods.Lorenz96.sakov2008 import HMM   # Expected rmse.a:
from Lorenz96_exp import HMM   # Expected rmse.a:

from matplotlib import pyplot as plt

# dpr.set_seed(3000);

xx, yy = HMM.simulate()

#xp = da.Var3D(xB=0.02)
#xp = da.EnVar3D(xB=0.02)
#xp = da.Var3D(xB=0.02)
#xp = da.Var4D(xB=0.02)
#xp = da.Var4D_reduce(xB=0.02, Neff=40)
#xp = da.Var4D_reduce(xB=0.02, Neff=36)
#xp = da.Var4D_adj(xB=0.02)
#xp = da.Var3D_grad(xB=0.1)
#xp = da.EnKF("Sqrt", N=20, infl=1.05, rot=True)

#xp = da.iEnKS('Sqrt'  , N=10  , infl=1.2, rot=True)
#xp = da.iEnKS_ext('Sqrt'  , N=16  , infl=1.2, rot=False, use_ctl=True, Nc=10, xB=0.02)
xp = da.iEnKS_ext('Sqrt'  , N=16  , infl=1.2, rot=False, use_ctl=True, use_tlm=True, Nc=10, xB=0.02)
#xp = da.iEnKS_ext('Sqrt'  , N=16  , infl=1.2, rot=False, use_ctl=True)
#xp = da.iEnKS_ext('Sqrt'  , N=16  , infl=1.2, rot=False, use_ctl=False)
print(xp)

xp.assimilate(HMM, xx, yy, liveplots=False)

#print(xp.stats)  # ⇒ long printout
xp.stats.average_in_time()

# Print some of these time-averages

# print(xp.avrgs)  # ⇒ long printout
print(xp.avrgs.tabulate(["rmse.a", "rmv.a"]))

xp.stats.replay(
#    speed=1.0  # `speed` does not work in notebooks
)

# ### Further diagnostic plots

import dapper.tools.viz as viz

viz.plot_rank_histogram(xp.stats)
viz.plot_err_components(xp.stats)
#viz.plot_hovmoller(xx)
#viz.plot_hovmoller(xx,tseq=HMM.tseq)

plt.pause(3)
 
