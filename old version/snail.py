

import matplotlib.pyplot as aplot
import numpy as np
from scipy.ndimage import gaussian_filter

pi2 = 2*np.pi
phi = np.linspace(-0.6*pi2,1.6*pi2,6001)

def findphim(beta,ext):
    thig = -beta*np.cos(phi)-3*np.cos((ext*pi2-phi)/3)
    return phi[np.argmin(thig)]


beta = np.linspace(0.05,0.35,31)
ext = np.linspace(0.0,1.0,1001)

phim = np.zeros((31,1001))
e2dc = np.zeros((31,1001))
e2ac = np.zeros((31,1001))
e3dc = np.zeros((31,1001))
e3ac = np.zeros((31,1001))
e4dc = np.zeros((31,1001))
for idxb,bbb in enumerate(beta):
    for idxe,eext in enumerate(ext):
        pm = findphim(bbb,eext)
        phim[idxb][idxe] = pm
        e2dc[idxb][idxe] = bbb*np.cos(pm)+1/3.0*np.cos((eext*pi2-pm)/3)
        e2ac[idxb][idxe] = -1/9.0*np.sin((eext*pi2-pm)/3)
        e3dc[idxb][idxe] = (-bbb*np.sin(pm)+np.sin((eext*pi2-pm)/3)/9)/6
        e3ac[idxb][idxe] = np.cos((eext*pi2-pm)/3)/27/6
        e4dc[idxb][idxe] = (-bbb*np.cos(pm)-np.cos((eext*pi2-pm)/3)/27)/24

kerrfreeidx = []
kerrfreee2dc = []
kerrfreee2ac = []
kerrfreee3dc = []
kerrfreee3ac = []
for iii in range(31):
    kfidx = np.argmin(np.abs(e4dc[iii][:500])) #keep one side
    kerrfreeidx.append(kfidx)
    kerrfreee2dc.append(e2dc[iii][kfidx])
    kerrfreee2ac.append(e2ac[iii][kfidx])
    kerrfreee3dc.append(e3dc[iii][kfidx])
    kerrfreee3ac.append(e3ac[iii][kfidx])


# produces main text fig.3a
fig,ax = aplot.subplots(1,1)
cont1 = ax.contourf(ext,beta,e4dc)
for iii in range(31):
    if iii==5:
        ax.scatter(ext[kerrfreeidx[iii]],beta[iii],marker="x",s=50,color='#ff0000',label='switched point')
    elif iii==25:
        ax.scatter(ext[kerrfreeidx[iii]],beta[iii],marker="x",s=50,color='#8800ff',label='original point')
    else:
        ax.scatter(ext[kerrfreeidx[iii]],beta[iii],marker="x",s=10,color='#ffffff')
ax.set_xlabel(r'external flux $\phi_{dc}$',fontsize=15)
ax.set_ylabel(r'snail asymmetry $\beta$',fontsize=15)
ax.tick_params(axis='both',which='major',labelsize=12)
# ax.set_title('static Kerr coefficient $E^{(4)}/E_J$',fontsize=20)
# ax.legend(fontsize=10)
fig.colorbar(cont1)
aplot.tight_layout()
aplot.show()



# produces main text fig.3b
fig,ax = aplot.subplots(1,1)
# ax.plot(beta,np.abs(kerrfreee2dc),color='#00ffff',label='e2dc')
# ax.plot(beta,np.abs(kerrfreee2ac),color='#aa6600',label='e2ac')
ax.plot(beta,np.abs(kerrfreee3dc),color='#ff6600',label=r'$E^{(3)}_{dc}$')
ax.plot(beta,np.abs(kerrfreee3ac),color='#00aaaa',label=r'$E^{(3)}_{ac}$')
ax.axhline(0,color='#aaaaaa')
ax.axvline(0.1,color='#aa0000',linestyle='--',linewidth=1)
ax.axvline(0.3,color='#0000aa',linestyle='--',linewidth=1)
ax.set_xlabel(r'snail asymmetry $\beta$',fontsize=15)
ax.tick_params(axis='both',which='major',labelsize=12)
# ax.set_title('third order nonlinearity along Kerr free line',fontsize=17)
aplot.ylim(-0.01,0.05)
aplot.legend(fontsize=15)
aplot.tight_layout()
aplot.show()



# produces main text fig.9ab
b = 0.1
ext = np.linspace(0.0,1.0,1001)
phim = np.linspace(0.0,0.0,1001)
for iii,eext in enumerate(ext):
    phim[iii] = findphim(b,eext)
def find_n(tlist,ttt):
    return np.argmin(np.abs(tlist-ttt))
e2dc = b*np.cos(phim)+1/3*np.cos((ext*pi2-phim)/3)
e2ac = -1/9.0*np.sin((ext*pi2-phim)/3)
Ej = 800*1000*pi2
Ec = 22.358*pi2 #this is the value for 1.4m detune, 0.354 flux, 800G Ej
om = np.sqrt(8*Ej*Ec*e2dc)
om_gauss = gaussian_filter(om,sigma=5)
sense = np.linspace(0.0,0.0,1001)
for iii in range(999):
    sense[iii+1]=(om_gauss[iii+2]-om_gauss[iii])/(ext[iii+2]-ext[iii])
sense[0] = sense[1]
sense[1000] = sense[999]
sense_filter = gaussian_filter(sense,sigma=5) #gaussian blur, sigma=how many points(radius) to blur
fig,ax = aplot.subplots(1,2)
ax[0].plot(ext,om/1000/pi2,color='#00ffff',label='omega')
ax[0].axvline(0.355,color='#aaaaaa',linestyle='--',label='kerr free')
ax[1].plot(ext,sense_filter/1000/pi2,color='#5500bb',label='sense')
ax[1].axvline(0.355,color='#aaaaaa',linestyle='--',label='kerr free')
# ax[1].set_xlabel(r'$\Phi_{ext}$')
# ax[1].set_ylabel('MHz per 0.001 flux')
ax[0].legend()
ax[1].legend()
aplot.tight_layout()
aplot.show()


