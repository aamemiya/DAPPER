import dapper as dpr
import dapper.da_methods as da
from dapper.mods.Lorenz96.sakov2008 import HMM   # Expected rmse.a:

from matplotlib import pyplot as plt

# dpr.set_seed(3000);

HMM.tseq.T = 60  # shorten experiment
xx, yy = HMM.simulate()

#xp = da.LETKF(N=20, infl=1.02, loc_rad=4)
#xp = da.Climatology()
#xp = da.OptInterp()
xp = da.Var3D(xB=0.1)
#xp = da.LETKF(N=20, infl=1.02, loc_rad=4)
print(xp)

xp.assimilate(HMM, xx, yy, liveplots=False)

# print(xp.stats)  # ⇒ long printout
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
viz.plot_hovmoller(xx)

plt.pause(999)
 
