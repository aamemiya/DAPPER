# ## Illustrate usage of DAPPER to run MANY benchmark experiments.
#
# Launch many experiments (to explore a bunch of control variables),
# and plot the compiled results as in a variety of ways.
#
# As an example, we will reproduce Figure 6.6 from reference [1],
# or Figure 5.7 of https://cerea.enpc.fr/HomePages/bocquet/teaching/assim-mb-en-0.52.pdf
# The figure reveals the (relative) importance (in the EnKF) of
# localization and inflation. The results are plotted using basic_3b.py
# and can be seen here https://github.com/nansencenter/DAPPER#highlights
#
# The code also demonstrates:
# - Parallelization (accross independent experiments) with mp=True/Google.
# - Data management with xpSpace: load, sub-select, print, plot.
#
# [1]: Asch, Bocquet, Nodet:
#      "Data Assimilation: Methods, Algorithms, and Applications",
#      Figure 6.6. Alternatively, see figure 5.7 of
#      http://cerea.enpc.fr/HomePages/bocquet/teaching/assim-mb-en.pdf .

# #### Imports

# %matplotlib notebook
import numpy as np

import dapper as dpr
import dapper.da_methods as da

# #### Hidden Markov Model

from Lorenz96_exp import HMM   # Expected rmse.a:

def setup(hmm, xp):
    """Experiment init.: Set Lorenz-96 forcing. Seed. Simulate truth/obs."""
    import dapper as dpr  # req. on clusters
    import dapper.mods.Lorenz96 as core

#    core.Force = xp.Force
    return dpr.seed_and_simulate(hmm, xp)


# NB: This is shorter than ref. [1], but we also use repetitions (a seed list).
HMM.tseq.Ko = 1440

# #### DA method configurations

# Param ranges
params = dict(
    xB=[0.001, 0.0015, 0.002, 0.0025, 0.003, 0.0035, 0.004, 0.008, 0.01, 0.02, 0.04, 0.08, 0.1],
#    xB=[0.002, 0.003, 0.004, 0.008, 0.01, 0.02, 0.04, 0.08, 0.1, 0.2, 0.4],
#    N=[5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 24, 26, 28, 30, 32, 36, 40],
    Neff=[6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 36, 40],
#    infl=1 + np.array([0, 0.01, 0.02, 0.04, 0.07, 0.1, 0.2, 0.4]),
#    infl=1 + np.array([0, 0.01, 0.02, 0.04, 0.07, 0.1, 0.2, 0.4, 0.7, 1]),
#    Lag=[0,1],
#    loc_rad=dpr.round2sigfig([a * b for b in [0.1, 1, 10] for a in [1, 2, 4, 7]], 2),  ### no loc in variational 
)
# Combines all the params suitable for a method. See doc for dpr.combinator.
for_params = dpr.combinator(params, seed=3000 + np.arange(4))

xps = dpr.xpList()
xps += for_params(da.Climatology)
xps += for_params(da.OptInterp)
xps += for_params(da.Var3D)
xps += for_params(da.Var4D)
xps += for_params(da.Var4D_reduce)
#xps += for_params(da.iEnKS, upd_a='Sqrt', rot=False)
#xps += for_params(da.EnKF, upd_a='PertObs', rot=False)
#xps += for_params(da.EnKF, upd_a='Sqrt', rot=False)
#xps += for_params(da.iEnKS, upd_a='Sqrt', Lag=0, rot=False, wtol=1e-5)

# #### Run experiments

# Paralellize/distribute experiments across CPUs.
# mp = False  # 1 CPU only
mp = 7         # 7 CPUs
# mp = True      # All CPUs
# mp = "Google"  # Requires access to DAPPER cluster

scriptname = "work_exp3"  # since __file__ does not work in Jupyter
save_as = xps.launch(HMM, scriptname, mp, setup=setup)


# #### Print results

# Load data
if mp:
    xps = dpr.load_xps(save_as)
# Print as a flat list (as in basic_2.py)
# print(dpr.xpList(xps).tabulate_avrgs(statkeys=["rmse.a","rmv.a"]))

# Associate each control variable with a "coordinate"
xp_dict = dpr.xpSpace.from_list(xps)

# Print, split into tables by `outer` (also try None), and columns by `inner`.
tunable = {}
dims = dict(outer="da_method", inner="xB", mean="seed", optim=tunable)
xp_dict.print("rmse.a", dims, subcols=False)
xp_dict.print("rmv.a", dims, subcols=False)
xp_dict.print("rmv.f", dims, subcols=False)
xp_dict.print("rmv.s", dims, subcols=False)
