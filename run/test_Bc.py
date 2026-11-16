import dapper as dpr
import dapper.da_methods as da
#from dapper.mods.Lorenz96.sakov2008 import HMM   # Expected rmse.a:
from Lorenz96_exp import HMM   # Expected rmse.a:

from matplotlib import pyplot as plt

import numpy as np
from dapper.tools.matrices import CovMat

# dpr.set_seed(3000);

xx, yy = HMM.simulate()

print(xx.shape)
x_mean=np.std(xx,axis=0)
x_std=np.mean(xx,axis=0)

np.set_printoptions(precision=3)
np.set_printoptions(suppress=True)

print(x_mean)
print(x_std)

B = np.cov(xx.T)
B12 = CovMat(B).sym_sqrt

cutoff=20
eigen = CovMat(B).ews
vec = CovMat(B).V

M=HMM.Dyn.M
for j in range(40): 
    plt.plot(np.arange(M),np.sqrt(eigen[j])*vec[:,j])
    plt.ylim(-3,3)
    plt.title(np.sqrt(eigen[j]))
    plt.savefig("eigen_"+str(j).zfill(3)+".png")
    plt.close()
quit()

Ie = eigen * np.eye(M)

for cutoff in range(40,10,-1):
    Br =  vec[:,:cutoff] @ Ie[:cutoff,:cutoff] @ vec.T[:cutoff]
    dif = np.mean((B-Br)**2)/np.mean(B**2) 
    print(cutoff, dif)
quit()





#Br = B12 @ B12.T  
for j in range(3):
    print(B[j,:])
    print(Br[j,:])

quit()

