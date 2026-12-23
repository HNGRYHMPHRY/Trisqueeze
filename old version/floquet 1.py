

from qutip import *
import matplotlib as mpl
import matplotlib.pyplot as splot
import numpy as np
from tqdm import tqdm


pi2 = 2*np.pi
N = 40


om = 6500*pi2
omd = 6510*pi2
dq = om-omd
gg = 0.35*pi2
se = gg/dq

def findphim(beta,ext):
    phi = np.linspace(-0.6*pi2,1.6*pi2,2001)
    thig = -beta*np.cos(phi)-3*np.cos((ext-phi)/3)
    return phi[np.argmin(thig)]

# use even smaller junction here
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
print('big Ej','small Ej','Ec')
print(Ej/1000/pi2,beta*Ej/1000/pi2,Ec/pi2)


a = destroy(N)
ad = a.dag()
phi = phi0*(ad+a)
xquad = (ad+a)/np.sqrt(2)
pquad = (ad-a)/np.sqrt(2)*1j
def calculate_skewness(rho):    
    rot = np.linspace(0,1,50)*np.pi
    skew = np.zeros(50)
    for iii,rrr in enumerate(rot):
        y = xquad*np.cos(rrr)+pquad*np.sin(rrr)
        avg = expect(y,rho)
        skew[iii] = expect((y-avg)*(y-avg)*(y-avg),rho)
    return [np.amax(skew),rot[np.argmax(skew)]]


pac = 0.05*pi2 #drive amplitude
def e3t_function(t,args):
    p = args['pac']*np.cos(args['freq']*t)
    return -beta*np.sin(phim)+1/9.0*np.sin((phiextdc+p-phim)/3)
def e4t_function(t,args):
    p = args['pac']*np.cos(args['freq']*t)
    return -beta*np.cos(phim)-np.cos((phiextdc+p-phim)/3)/27
flo_ham = [om*ad*a,[phi*phi*phi*Ej/6,e3t_function]]


# # calculate floquet spectrum
sweep_n = 50
pac_sweep = np.linspace(0.0,0.2,sweep_n)*pi2
en_sweep = np.zeros((sweep_n,N))
for iii,ppp in tqdm(enumerate(pac_sweep)):
    fmodes,fen = floquet_modes(flo_ham,pi2/(3*omd),{'freq':3*omd,'pac':ppp})#use this expression it feels easier
    en_sweep[iii,:] = sorted(fen)

def enk(n):
    return n*om-(Ej/6*e3dc*phi0**3)**2/om*(30*n*n+30*n+11)
sampcolors = mpl.colormaps['turbo']._resample(N)(range(N))

# # plot full spectrum (appendix figure.S3a)
# for lv in range(N):
#     splot.plot(pac_sweep/pi2,en_sweep[:,lv]/pi2,color=sampcolors[lv],linewidth=1)



# plot mid part of spectrum, plus some parabolas(2nd order pertubation) (appendix figure.S3b)
skip_bottom = ((N-3)-(N-3)%3)//3+1
mid_num = ((N-1)-(N-1)%3)//3+1
for lv in range(mid_num):
    splot.plot(pac_sweep/pi2,en_sweep[:,lv+skip_bottom]/pi2,color=sampcolors[lv+skip_bottom],linewidth=3)
edc = Ej/6*e3dc*phi0**3
eac = Ej/6*e3ac*pac_sweep*phi0**3/2
for vv in range(mid_num):
    lv = vv*3
    # flo_en = om*lv-edc*edc/om*(30*lv**2+30*lv+11)#-eac*eac*om/(om*om-omd*omd)*(6*lv**2+6*lv+4)-eac*eac*om/(om*om-9*omd*omd)*(54*lv**2+54*lv+18)
    flo_en = enk(lv)+eac**2*(lv+3)*(lv+2)*(lv+1)*(1/(enk(lv)-enk(lv+3)-3*omd)+1/(enk(lv)-enk(lv+3)+3*omd))+eac**2*lv*(lv-1)*(lv-2)*(1/(enk(lv)-enk(lv-3)-3*omd)+1/(enk(lv)-enk(lv-3)+3*omd))+9*eac**2*(lv+1)*(lv+1)*(lv+1)*(1/(enk(lv)-enk(lv+1)-3*omd)+1/(enk(lv)-enk(lv+1)+3*omd))+9*eac**2*lv*lv*lv*(1/(enk(lv)-enk(lv-1)-3*omd)+1/(enk(lv)-enk(lv-1)+3*omd))
    flo_en = (flo_en+1.5*omd)%(3*omd)-1.5*omd
    # splot.plot(pac_sweep/pi2,np.ones(sweep_n)*flo_en/pi2,color='#ff0000',linewidth=1,linestyle='--')
splot.xlabel(r'$\phi_{ac}$')
splot.ylabel(r"$\varepsilon_N$")
splot.tight_layout()
splot.show()

















