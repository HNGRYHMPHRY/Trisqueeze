

from qutip import *
import matplotlib as mpl
import matplotlib.pyplot as aplot
import matplotlib.patches as mpatches
import numpy as np
from tqdm import tqdm

centi = 1/2.54
pi2 = 2*np.pi
xvec = np.linspace(-5,5,256)
N = 200


a = destroy(N)
ad = a.dag()
q = (ad+a)/np.sqrt(2)
p = 1j*(ad-a)/np.sqrt(2)


tristate = (-0.13j*(ad*ad*ad+a*a*a)).expm()*fock(N,0)


def skewnessfunc(qquad,instate):
    avrg = expect(qquad,instate)
    return expect((qquad-avrg)*(qquad-avrg)*(qquad-avrg),instate)

quad = np.cos(np.pi/6)*q+np.sin(np.pi/6)*p #max quadrature of 0deg trisqueeze state

# produces main text figure.4a
C = np.linspace(0,0.2,100)
avrg = np.zeros(100)
varq = np.zeros(100)
skew = np.zeros(100)
varqfi = np.zeros(100)
for iii,ccc in enumerate(C):
    tristate = (-ccc*1j*(ad*ad*ad+a*a*a)).expm()*fock(N,0)
    avrg[iii] = expect(quad,tristate)
    varq[iii] = variance(quad,tristate)
    skew[iii] = expect((quad-avrg[iii])*(quad-avrg[iii])*(quad-avrg[iii]),tristate)
    varqfi[iii] = variance(ad*a,tristate)
fig,ax = aplot.subplots(1,1)
ax.plot(C,-skew/np.amax(-skew),color='#0000ff',label='skewness')
ax.plot(C,varqfi/np.amax(varqfi),color='#aa00dd',label='fisher')
ax.set_xlabel('trisqueeze C')
aplot.legend()
aplot.tight_layout()
aplot.show()




# produces main text figure.4b
rot = np.linspace(0,1,100)*pi2
avrg = 1j*np.zeros(100)
varq = 1j*np.zeros(100)
skew = 1j*np.zeros(100)
for iii,rrr in tqdm(enumerate(rot)):
    tristate = (-1j*rrr*ad*a).expm()*(-0.13j*(ad*ad*ad+a*a*a)).expm()*fock(N,0)
    avrg[iii] = expect(q,tristate)
    varq[iii] = variance(q,tristate)
    skew[iii] = expect((q-avrg[iii])*(q-avrg[iii])*(q-avrg[iii]),tristate)
fig,ax = aplot.subplots(1,1,figsize=(5,5))
ax.plot(varq*np.cos(rot),varq*np.sin(rot),color='#0066ff',label='variance')
ax.plot(skew*np.cos(rot),skew*np.sin(rot),color='#ff00ff',label='skewness')
ax.add_patch(mpatches.Circle((0,0),radius=1.5,fill=False))
ax.set_aspect('equal',adjustable='box')
aplot.legend()
aplot.tight_layout()
aplot.show()






