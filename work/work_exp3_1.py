import dapper as dpr
import dapper.da_methods as da
#from dapper.mods.Lorenz96.sakov2008 import HMM   # Expected rmse.a:
from Lorenz96_exp import HMM   # Expected rmse.a:

from matplotlib import pyplot as plt
import numpy as np
#### fix random seed
dpr.set_seed(3000);

xx, yy = HMM.simulate()
#xx_show=xx[1:]
#yy_show=np.stack(yy,axis=0)
#plt.scatter(xx_show[:,0],yy_show[:,0])
#plt.savefig("scat.png")
#plt.close()
#quit()

#xp = da.Var4D(xB=0.0035)
xp = da.Var3D(xB=0.0035)

print(xp)
xp.assimilate(HMM, xx, yy, liveplots=False)
#xp.assimilate(HMM, xx, yy, liveplots=True)

#### for quicklook
#if xp.da_method == "iEnKF": 
#    xp.stats.spread.rms.a = xp.stats.spread.rms.s

print(xp.stats.spread.rms)  # ⇒ long printout
quit()

#print(xp.stats)  # ⇒ long printout
#print(xp.stats.iters)  # ⇒ long printout
#quit()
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

plt.pause(10)
 
