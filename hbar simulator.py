

from qutip import *
import matplotlib as mpl
import matplotlib.pyplot as bplot
bplot.rcParams["savefig.directory"] = "C:/Users/lhdre/Desktop/"
import matplotlib.patches as mpatches
import numpy as np
from tqdm import tqdm
from scipy.ndimage import gaussian_filter

centi = 1/2.54
pi2 = 2*np.pi

Nsnail = 30 #30 should be enough, maybe 25
Ncav = 20 #for final cavity trisqueeze state 30 is enough

def findphim(beta,ext):
    phi = np.linspace(-0.6*pi2,1.6*pi2,2001)
    thig = -beta*np.cos(phi)-3*np.cos((ext-phi)/3)
    return phi[np.argmin(thig)]

beta = 0.1 #snail asymmetry factor
phiextdc = 0.353*pi2 #snail flux bias
phim = findphim(beta,phiextdc)

e2dc = beta*np.cos(phim)+1/3.0*np.cos((phiextdc-phim)/3)
e2ac = -1/9.0*np.sin((phiextdc-phim)/3)
e3dc = -beta*np.sin(phim)+1/9.0*np.sin((phiextdc-phim)/3)
e3ac = 1/27.0*np.cos((phiextdc-phim)/3)
e4dc = -beta*np.cos(phim)-np.cos((phiextdc-phim)/3)/27
e4ac = 1/81.0*np.sin((phiextdc-phim)/3)

om = 6500*pi2 #snail center freq
omc = 6501.4*pi2 #hbar center freq

dq = om-omc
gg = 0.35*pi2 #snail hbar coupling
xi = gg*gg/dq
se = gg/dq
pac = 0.100*pi2 #flux drive amplitude

# bring back Ej and Ec
Ej = 800*1000*pi2
Ec = om**2/8/Ej/e2dc
phi0 = np.sqrt(om/2/e2dc/Ej)
# print('big Ej','small Ej','Ec')
# print(Ej/1000/pi2,beta*Ej/1000/pi2,Ec/pi2)
# print('g2dc','g2ac','g3dc','g3ac','g4dc','g4ac')
# print(Ej/2*e2dc*phi0**2/pi2,Ej/2*e2ac*pac*phi0**2/pi2,Ej/6*e3dc*phi0**3/pi2,Ej/6*e3ac*pac*phi0**3/pi2,Ej/24*e4dc*phi0**4/pi2,Ej/24*e4ac*pac*phi0**4/pi2) #produces main text table.1


T = 0.5
dt = pi2/omc/18
nt = int(T/dt)
print('simulator time(us)',T)
print('num of steps',nt)
timelist = np.linspace(0,T,nt)


a = tensor(destroy(Nsnail),qeye(Ncav))
ad = a.dag()
c = tensor(qeye(Nsnail),destroy(Ncav))
cd = c.dag()
phi = phi0*(ad+a)

def calculate_skewness(rho):    
    cop = destroy(rho.dims[0][0])
    copd = cop.dag()
    xquad = (copd+cop)/np.sqrt(2)
    pquad = (copd-cop)/np.sqrt(2)*1j

    rot = np.linspace(0,1,50)*np.pi
    skew = np.zeros(50)
    for iii,rrr in enumerate(rot):
        y = xquad*np.cos(rrr)+pquad*np.sin(rrr)
        avg = expect(y,rho)
        skew[iii] = expect((y-avg)*(y-avg)*(y-avg),rho)
    return [np.amax(skew),rot[np.argmax(skew)]]


# Turn drive on slowly
flter = 1*timelist
for fff in range(nt):
    flter[fff] = 1.0 if flter[fff]>0.2*T else 0.0
nedg = 0.05
n_edgelength = int(nedg/dt)
flter = gaussian_filter(flter,sigma=n_edgelength,mode='nearest')


phiextac = flter*pac*np.cos(3*omc*timelist)
e3t = -beta*np.sin(phim)+1/9.0*np.sin((phiextdc+phiextac-phim)/3)
e4t = -beta*np.cos(phim)-np.cos((phiextdc+phiextac-phim)/3)/27

# to be precise we should start from ground state instead of (00)
# although in fact it doesn't matter that much
Ham0 = om*ad*a+omc*cd*c-gg*(ad-a)*(cd-c)+phi*phi*phi*e3dc*Ej/6+phi*phi*phi*phi*e4dc*Ej/24
e0,r0 = Ham0.groundstate()
Ham = [om*ad*a+omc*cd*c-gg*(ad-a)*(cd-c),[phi*phi*phi,e3t*Ej/6],[phi*phi,e2ac*phiextac*Ej/2],[phi*phi*phi*phi,e4t*Ej/24]]



# # new simulation come here
# out = mesolve(Ham,r0,timelist,[],[],progress_bar=True,options=Options(store_states=True))
# # qsave(out,'E:/%.1f detune %.3f phi %.2f time %.2f ramp %.3f pac'%(-dq/pi2,phiextdc/pi2,T,nedg,pac/pi2)) #save simulation data for further use
# sim_res = out.states
# sim_time = out.times




# # produces main text fig.6a
# skew_ext1 = []
# skew_ext2 = []
# extlist1 = [0.343,0.345,0.348,0.350,0.351,0.352,0.353,0.354,0.355,0.356,0.357,0.358,0.359]
# extlist2 = [0.360,0.361,0.362,0.363,0.364,0.365,0.366]
# for eee in tqdm(extlist1):
#     dstate = qload('E:/1.4 detune %.3f phi 0.50 time 0.05 ramp 0.100 pac'%eee).states[-1].ptrace(1)
#     skew_ext1.append(calculate_skewness(dstate)[0])
# for eee in tqdm(extlist2):
#     dstate = qload('E:/1.4 detune %.3f phi 0.50 time 0.02 ramp 0.100 pac'%eee).states[-1].ptrace(1)
#     skew_ext2.append(calculate_skewness(dstate)[0])
# bplot.subplot(111)
# bplot.plot(extlist1,skew_ext1,linestyle='--',linewidth=1,color='#5500dd',marker='x',markersize=10)
# bplot.plot(extlist2,skew_ext2,linestyle='--',linewidth=1,color='#00bb33',marker='x',markersize=10)
# bplot.xlabel('external flux')
# bplot.tight_layout()
# bplot.show()



# # produces main text fig.6b
# skew_pac = []
# paclist = [0.08,0.085,0.09,0.095,0.1,0.105,0.110,0.115,0.120,0.125,0.130,0.140]
# for pcc in tqdm(paclist):
#     daata = qload('E:/1.4 detune 0.353 phi 0.50 time 0.05 ramp %.3f pac'%pcc)
#     skew_pac.append(calculate_skewness(daata.states[-1].ptrace(1))[0])
# bplot.subplot(111)
# bplot.plot(paclist,skew_pac,color='#02DD27',linestyle='--',linewidth=0.8,marker='d',markersize=7)
# bplot.xlabel('flux drive amplitude')
# bplot.tight_layout()
# bplot.show()



# # produces appendix fig.S7
# paclist = [0.05,0.08,0.10,0.13,0.16]
# rolor = mpl.colormaps['rainbow']._resample(len(paclist))(range(len(paclist)))
# bplot.subplot(111)
# for ppp,pcc in tqdm(enumerate(paclist)):
#     daata = qload('E:/single 0.353 phi 1.00 time 0.05 ramp %.3f pac'%pcc)
#     tslice = daata.times[::int(len(daata.times)/200)]
#     sslice = daata.states[::int(len(daata.times)/200)]
#     bro = np.zeros(len(tslice))
#     for idd,sss in enumerate(sslice):
#         psss = sss.ptrace(0)
#         aop = destroy(psss.dims[0][0])
#         bro[idd] = expect(aop.dag()*aop,psss)
#     bplot.plot(tslice,bro,color=rolor[ppp],label='%.2f'%pcc)
# bplot.axhline(2,color='#aaaaaa',linestyle='--',linewidth=0.8)#the value of 0.2j trisqueeze state, rough estimation of upper threshold
# bplot.xlabel('time')
# bplot.legend()
# bplot.tight_layout()
# bplot.show()



# reuse data come here
load_data = qload('E:/1.0 detune 0.353 phi 0.50 time 0.05 ramp 0.100 pac')
sim_res = load_data.states
sim_time = load_data.times
# do not comment
read_points = len(sim_time)
print('read time(us)',sim_time[-1])
print('read points',read_points)

# shows main text fig.5&10 (if the corresponding parameters are given and qloaded)
fig,ax = bplot.subplots(1,1)
plot_wigner(sim_res[-1].ptrace(1),fig=fig,ax=ax)
bplot.show()




