import dapper as dpr
import dapper.da_methods as da
#from dapper.mods.Lorenz96.sakov2008 import HMM   # Expected rmse.a:
from Lorenz96_exp import HMM   # Expected rmse.a:

from matplotlib import pyplot as plt

import numpy as np
from dapper.tools.matrices import CovMat
from dapper.stats import center, inflate_ens, mean0
from dapper.tools.linalg import pad0, svd0, tinv

# dpr.set_seed(3000);

xx, yy = HMM.simulate()

print(xx.shape)
x_mean=np.std(xx,axis=0)
x_std=np.mean(xx,axis=0)

np.set_printoptions(precision=3)
np.set_printoptions(suppress=True)

N=50

# Initial ensemble
E = HMM.X0.sample(N)
Eo = HMM.Obs(0)(E)
Y, xo = center(Eo)  # Get obs {anomalies, mean}.
 
print(Y.shape)

V, s, UT = svd0(Y)  # Decompose Y0.
print(V.shape)
print(s.shape)
for j in range(40):
    print(j,"s[j]**2",s[j]**2,"V",np.sum(V[j]**2))
for j in range(40,50):
    print(j,"V",np.sum(V[j]**2))
print("s**2",s**2)
print("pad0",pad0(s**2,N))
C = V * ((pad0(s**2, N) + (N-1)) ** -1) @ V.T

print(C.shape)

