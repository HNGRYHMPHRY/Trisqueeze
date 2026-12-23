

from qutip import *
import matplotlib.pyplot as splot
import numpy as np
from tqdm import tqdm

centi = 1/2.54
pi2 = 2*np.pi
N = 20
Nk2 = 3
Nk = Nk2*2+1

om = 6500*pi2
omd = 6510*pi2*3
dq = om-omd/3
gg = 0.35*pi2
se = gg/dq

def findphim(beta,ext):
    phi = np.linspace(-0.6*pi2,1.6*pi2,2001)
    thig = -beta*np.cos(phi)-3*np.cos((ext-phi)/3)
    return phi[np.argmin(thig)]

beta = 0.1
phiextdc = 0.418*pi2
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
xquad = (ad+a)/np.sqrt(2)
pquad = (ad-a)/np.sqrt(2)*1j
def calculate_skewness(rho):    
    rot = np.linspace(0,1,50)*np.pi #just rotate around and find orientation
    skew = np.zeros(50)
    for iii,rrr in enumerate(rot):
        y = xquad*np.cos(rrr)+pquad*np.sin(rrr)
        avg = expect(y,rho)
        skew[iii] = expect((y-avg)*(y-avg)*(y-avg),rho)
    return [np.amax(skew),rot[np.argmax(skew)]] #orientation works like (1j*-orient*copd*cop).expm(), pretty reliable tbh

pac = 0.05*pi2 #drive amplitude

def e3t_function(t,args):
    p = args['pac']*np.cos(args['freq']*t)
    return -beta*np.sin(phim)+1/9.0*np.sin((phiextdc+p-phim)/3)
flo_ham = [om*ad*a,[phi*phi*phi*Ej/6,e3t_function]]

def collapse_shirley_state(instate,tt=0):
    fstate = basis(N,0)*0
    for nx in range(Nk):
        for ix in range(N):
            fstate += instate.full()[nx*N+ix][0]*basis(N,ix)*np.exp(1j*omd*nx*tt)
    return fstate

def mate(sss,k1,n1,k2,n2):
    if (k1==k2) and (n1==n2):
        return 0+0j
    else:
        return (sss*tensor(basis(Nk,k2),basis(N,n2))).overlap(tensor(basis(Nk,k1),basis(N,n1)))

def dEn(k1,n1,k2,n2):
    return (n1-n2)*om+(k1-k2)*omd

def shirley(h0,h1):
    sh = tensor(qeye(Nk),qeye(N))*0
    for ik in range(Nk):
        sh += tensor(projection(Nk,ik,ik),h0+(ik-Nk2)*omd*qeye(N))
        if ik>0:
            sh += tensor(projection(Nk,ik-1,ik),h1)+tensor(projection(Nk,ik,ik-1),h1)
    return sh


# shirley method, produces appendix fig.S5
h0 = om*ad*a+Ej/6*e3dc*phi*phi*phi
sweep_n = 80
pac_sweep = np.linspace(0.020,0.100,sweep_n)*pi2
en_sweep = np.zeros((sweep_n,N))
first2lvls = np.zeros((2,sweep_n))
en2 = np.zeros((2,sweep_n))
for iii,ppp in tqdm(enumerate(pac_sweep)):    
    h1p = Ej/6*e3ac*ppp*phi*phi*phi
    shhh = shirley(h0,h1p)
    eenergies,ess = shhh.eigenstates()
    ftuple = []
    for fff in range(len(ess)):
        ftuple.append((eenergies[fff],collapse_shirley_state(ess[fff])))
    ftuple = sorted(ftuple,key=lambda x:np.abs(x[0]))
    en2[0][iii] = min(ftuple[0][0],ftuple[1][0])
    en2[1][iii] = max(ftuple[0][0],ftuple[1][0])
    first2lvls[0][iii] = calculate_skewness(ftuple[0][1])[0]
    first2lvls[1][iii] = calculate_skewness(ftuple[1][1])[0]
fig,ax = splot.subplots(2,1)
ax[0].plot(pac_sweep/pi2,en2[0],color='#0000ff',label='$u_3$')
ax[0].plot(pac_sweep/pi2,en2[1],color='#ff0000',label='$u_0$')
ax[0].legend()
ax[1].plot(pac_sweep/pi2,first2lvls[0],color='#ff0000')
ax[1].plot(pac_sweep/pi2,first2lvls[1],color='#0000ff')
splot.tight_layout()
splot.show()


# # theoretical state using 2nd pertubation (appendix fig.S4a&b)
# f036 = basis(N,0)+basis(N,3)*np.sqrt(6)*(Ej/6*e3ac*pac*phi0**3)/-3/dq+basis(N,6)*2*np.sqrt(5)*(Ej/6*e3ac*pac*phi0**3)**2/3/dq/dq
# f036 = f036.unit()
# fig,ax = splot.subplots(1,2)
# plot_wigner_fock_distribution(f036,fig=fig,axes=ax)
# splot.show()



# # find closest ideal state (appendix fig.S4a)
# ctest = np.linspace(0,0.2,100)
# ftest = np.linspace(0,0.2,100)*0
# for ii,ccc in enumerate(ctest):
#     tristate = (ccc*(ad*ad*ad-a*a*a)).expm()*fock(N,0)
#     ftest[ii] = fidelity(f036,tristate)
# cloc = np.argmax(ftest)
# closest_state = (ctest[cloc]*(ad*ad*ad-a*a*a)).expm()*fock(N,0)
# fig,ax = splot.subplots(1,2)
# plot_wigner_fock_distribution(closest_state,fig=fig,axes=ax)
# splot.show()







