import dapper as dpr
import dapper.da_methods as da
#from dapper.mods.Lorenz96.sakov2008 import HMM   # Expected rmse.a:
#from Lorenz96_exp import HMM   # Expected rmse.a:
from Lorenz96_long import HMM   # Expected rmse.a:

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

dist_zero_fac=3.651483717       ### SQRT(10.0d0/3.0d0) * 2.0d0

loc_rad=3
loc_cut=int(loc_rad * dist_zero_fac)

loc_rad=2

M=HMM.Dyn.M

#array_loc=np.zeros(M)
array_loc=np.zeros(2*loc_cut+1)
for j in range(-loc_cut,loc_cut+1):
    array_loc[j+loc_cut]=np.exp( -(0.5 * j/loc_rad)**2 )

j=0
#array_loc=np.roll(array_loc, j-loc_cut)

xx_loc= np.roll(xx,j+loc_cut)[:,:2*loc_cut+1] * array_loc[None,:]

B = np.cov(xx_loc.T)
B12 = CovMat(B).sym_sqrt
print(B)
print(B12)
quit()

B = np.cov(xx.T)
B12 = CovMat(B).sym_sqrt



cutoff=20
eigen = CovMat(B).ews
vec = CovMat(B).V

def get_dominant(vsmp):
    power = np.abs(np.fft.rfft(vsmp))**2
    power[0] = 0
    power += np.roll(power,1) + np.roll(power,-1)
    power /= 3
    return np.argmax(power).item()


#acr=np.zeros(nh)
#for j in range(nh):
#    acr[j] = np.mean(vsmp * np.roll(vsmp,j))
#
#acr /= acr[0]

lens=[]
for j in range(vec.shape[-1]):
    lens.append(get_dominant(vec[:,j]))
print(lens)
plt.plot(np.arange(len(lens))+1,lens,linestyle="",marker="*")
plt.ylim(0,HMM.Dyn.M//2)
plt.title("dominant wavenumber")
plt.savefig("wavenumber.png")
plt.close()


eigen = eigen / np.sum(eigen) * 100

for j in range(1,len(eigen)):
    eigen[j]+=eigen[j-1]
print(eigen)
plt.plot(np.arange(len(eigen))+1,eigen)
plt.ylim(0,100)
plt.title("Explained variance")
plt.savefig("var_intg.png")
plt.close()

quit()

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

