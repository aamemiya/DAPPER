# ## Multiple synthetic benchmark experiments

# ### Imports
# <b>NB:</b> If you're on <mark><b>Gooble Colab</b></mark>,
# then replace `%matplotlib notebook` below by\
# `!python -m pip install git+https://github.com/nansencenter/DAPPER.git`\
# Also note that liveplotting does not work on Colab.

# %matplotlib notebook
import dapper as dpr  # noqa: I001
import dapper.da_methods as da

# ### DA method configurations

from Lorenz96_exp import HMM   # Expected rmse.a:

xps = dpr.xpList()
xps += da.Climatology()                                      # 7.6
xps += da.OptInterp()                                        # 1.25
xps += da.Var3D(xB=0.02)                                      # 1.03
xps += da.Var3D(xB=0.02)                                      # 1.03
#xps += da.ExtKF(infl=12)                                     # 0.24
#xps += da.EnKF('Sqrt'   , N=20  , infl=1.02, rot=True)       # 0.63
#xps += da.LETKF(          N=7 , infl=1.04, rot=True, loc_rad=4)  # 0.22

# ### Launch

# Write some more non-arg parameters to the `xps`. In this case we set the seed,
# so that repeat experiments produce exactly the same result.

for xp in xps:
    xp.seed = 3000

# Adjust experiment duration

HMM.tseq.T = 50

# Run/assimilate (for each `xp` in `xps`)

save_as = xps.launch(HMM, liveplots=False)

# ### Print results

print(xps.tabulate_avrgs(statkeys=["err.rms.a", "crps.rms.a"]))
