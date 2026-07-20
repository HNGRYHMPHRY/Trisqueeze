

from qutip import *
import matplotlib as mpl
import matplotlib.pyplot as splot
import numpy as np
from tqdm import tqdm
from scipy.ndimage import gaussian_filter


centi = 1/2.54
pi2 = 2*np.pi
N = 20

om = 6500*pi2

def findphim(beta,ext):
    phi = np.linspace(-0.6*pi2,1.6*pi2,2001)
    thig = -beta*np.cos(phi)-3*np.cos((ext-phi)/3)
    return phi[np.argmin(thig)]

beta = 0.1
phiextdc = 0.353*pi2
phim = findphim(beta,phiextdc)

e2dc = beta*np.cos(phim)+1/3.0*np.cos((phiextdc-phim)/3)
e2ac = -1/9.0*np.sin((phiextdc-phim)/3)
e3dc = -beta*np.sin(phim)+1/9.0*np.sin((phiextdc-phim)/3)
e3ac = 1/27.0*np.cos((phiextdc-phim)/3)
e4dc = -beta*np.cos(phim)-np.cos((phiextdc-phim)/3)/27
e4ac = 1/81.0*np.sin((phiextdc-phim)/3)

Ej = 800*1000*pi2
Ec = om**2/8/Ej/e2dc
phi0 = np.sqrt(om/2/e2dc/Ej)

a = destroy(N)
ad = a.dag()
phi = phi0*(ad+a)

# produces appendix fig.S4c
splot.subplot(111)
omd = 3*pi2*np.array([6504,6506,6508,6510,6515,6520])
rolor = mpl.colormaps['cool']._resample(len(omd))(range(len(omd)))
for id,dd in enumerate(omd):
    dq = om-dd/3
    pac_sweep = np.linspace(0,0.1,100)*pi2
    cgtest = np.linspace(0,0.1,100)*0
    for ii,pcc in tqdm(enumerate(pac_sweep)):
        fff = basis(N,0)+basis(N,3)*np.sqrt(6)*(Ej/6*e3ac*pcc*phi0**3)/-3/dq+basis(N,6)*2*np.sqrt(5)*(Ej/6*e3ac*pcc*phi0**3)**2/3/dq/dq
        fff = fff.unit()
        ctest = np.linspace(0,0.2,100)
        ftest = np.linspace(0,0.2,100)*0
        for jj,ccc in enumerate(ctest):
            tristate = (ccc*(ad*ad*ad-a*a*a)).expm()*fock(N,0)
            ftest[jj] = fidelity(fff,tristate)
        cgtest[ii] = ctest[np.argmax(ftest)]
    splot.plot(Ej/6*e3ac*pac_sweep*phi0**3/pi2,gaussian_filter(cgtest,sigma=3,mode='nearest'),label='%.1f'%np.abs(dq/pi2),color=rolor[id])
splot.xlabel(r'$g_{ac}^{(3)}$')
splot.ylim(-0.01,0.175)
splot.legend()
splot.tight_layout()
splot.show()





