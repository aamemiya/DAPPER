# ## Plot the results generated in example `basic_3a`

# #### Imports

import matplotlib.pyplot as plt

import dapper as dpr
import dapper.tools.viz as viz

# #### Load

# Paths
save_as = dpr.rc.dirs.data / "work_exp3"
# save_as /= "run_2020-11-11__20-36-36"
save_as /= dpr.find_latest_run(save_as)

# Load
xps = dpr.load_xps(save_as)
xp_dict = dpr.xpSpace.from_list(xps)


# #### Plot

# Single out (highlight) particular settings, to add as a line to the plot.
# NOTE: using `infl=1.01` tells a similar story (to infl=1),
# but does not requires such long time series (or many seeds)
# in order to produce a smooth (statistically converged) plot of results.

#highlight = xp_dict.label_xSection
#highlight("NO-infl", ("infl"), da_method="LETKF", infl=1.01)
#highlight("NO-infl/loc", ("infl"), da_method="EnKF", infl=1.01)

# Choose attribute roles for plot

tunable = {}
dims = dict(outer=None, inner="xB", mean="seed", optim=tunable)

# Define linestyle rules

def get_style(coord):
    S = viz.default_styles(coord, True)
    if coord.da_method == "Var3D":
        S.c = "C1"
    elif coord.da_method == "Var4D":
        S.c = "C2"

    return S


# Plot

#tables = xp_dict.plot("rmse.a", dims, get_style, title2=save_as)
tables = xp_dict.plot("rmse.a", dims, get_style, title2=save_as)
viz.default_fig_adjustments(tables)
plt.pause(10)

tables = xp_dict.plot("rmv.a", dims, get_style, title2=save_as)
viz.default_fig_adjustments(tables)
plt.pause(10)

tables = xp_dict.plot("rmv.f", dims, get_style, title2=save_as)
viz.default_fig_adjustments(tables)
plt.pause(10)

tables = xp_dict.plot("rmv.s", dims, get_style, title2=save_as)
viz.default_fig_adjustments(tables)
plt.pause(30)

