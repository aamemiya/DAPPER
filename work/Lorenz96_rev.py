import numpy as np

import dapper.mods as modelling
from dapper.mods.Lorenz96 import LPs, Tplot, dstep_dx, step, x0
from dapper.tools.localization import nd_Id_localization

from dapper.mods.utils import ens_compatible

### 1 year, every 6 hours

BurnIn_step=100
Length=1440

##BurnIn_step=40
##Length=200

tseq = modelling.Chronology(0.005, dko=10, Ko=Length+BurnIn_step, Tplot=Tplot, BurnIn=BurnIn_step * 10 * 0.005)
#tseq = modelling.Chronology(0.05, dko=1, Ko=Length+BurnIn_step, Tplot=Tplot, BurnIn=BurnIn_step * 0.05)

#tseq = modelling.Chronology(0.05, dko=2, Ko=(Length+BurnIn_step)//2, Tplot=Tplot, BurnIn=BurnIn_step * 0.05)

### exp 2 
### every 1 day
#tseq = modelling.Chronology(0.05, dko=4, Ko=(Length+BurnIn_step)//4, Tplot=Tplot, BurnIn=BurnIn_step * 0.05)

### every 2 days
#tseq = modelling.Chronology(0.05, dko=8, Ko=(Length+BurnIn_step)//8, Tplot=Tplot, BurnIn=BurnIn_step * 0.05)

Nx = 40
x0 = x0(Nx)

Dyn = modelling.Operator(M=Nx, model=step, linear=dstep_dx, noise=0)

X0 = modelling.GaussRV(mu=x0, C=0.001)

def partial_func_Obs(Nx, obs_inds):
    Ny = len(obs_inds)

    xlim=3

    def myfunc(x):
        return xlim * np.tanh(x / xlim)

    @ens_compatible
    def model(x):
        return myfunc(x[obs_inds])

    def linear(x):
        H = np.zeros((Ny, Nx))
        H[range(Ny), obs_inds] = 1 / ( np.cosh(x[obs_inds]/xlim) )**2
        return H

    Obs = {
        "M": Ny,
        "model": model,
        "linear": linear,
    }
    return Obs


jj = np.arange(Nx)  # obs_inds
#jj = np.arange(0,Nx,2)  # obs_inds
Obs = modelling.Operator(
    **modelling.partial_Id_Obs(Nx, jj),
#    **partial_func_Obs(Nx, jj),
#    **modelling.partial_func_Obs(Nx, jj),
    noise=1,
    localizer=nd_Id_localization((Nx,), (2,)),
)

HMM = modelling.HiddenMarkovModel(Dyn, Obs, tseq, X0)

HMM.liveplotters = LPs(jj)


