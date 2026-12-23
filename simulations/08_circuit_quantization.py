
import numpy as np

ee = 1.6e-19
pi2 = 2*np.pi
h = 6.626e-34
hbar = h/pi2
fluxq = h/2/ee

oms = 6.5e9*pi2
cs = 753.805274433089e-15 # equivalent capacitance of the flux=0.418 model
ls = 1/oms/oms/cs # 0.795342844305 nH at bare 6.5 GHz
# print(ls)

c1 = 15e-15
c2 = 5e-15

omq = 7e9*pi2
cq = 120e-15
lq = 1/omq/omq/cq

oms = 6.5e9*pi2
ct0 = 2e-15

c0 = 200e-15
cms = 0.1e-15
lms = 1/oms/oms/cms
qm = 1000
rms = np.sqrt(lms/cms)/qm

omega_p2 = 1.0/lms/cms*(cms+c0)/c0
rp = 1.0/omega_p2/c0**2/rms
zp = rp/qm
lm = np.sqrt(zp**2/omega_p2)
cm = np.sqrt(1/omega_p2/zp**2)
omm = np.sqrt(omega_p2)

# the same as above
# omm = np.sqrt((c0+cms)/c0/cms/lms)
# lm = 1/omm**3/c0**2*np.sqrt(cms/lms)
# cm = np.sqrt(1+cms/c0)/(cms/c0)*c0

print('bvd series c l om')
print(cms*1e15,lms*1e9,oms/1e9/pi2)
print('bvd parallel c l om')
print(cm*1e15,lm*1e9,omm/1e9/pi2)

ct = ct0*c0/(ct0+c0)
cg = c2*ct/(c2+ct)
g2 = np.sqrt(omq*omm)/2*np.sqrt(cg/(cm+cg))*np.sqrt(cg/(cq+cg))
print('g2 ',g2/pi2/1e6)

cmat = np.zeros((4,4))

cmat[0][0] = c1+c2+ct
cmat[1][1] = c1+cs
cmat[2][2] = c2+cq
cmat[3][3] = cm+ct

cmat[0][1] = -c1
cmat[1][0] = -c1
cmat[0][2] = -c2
cmat[2][0] = -c2
cmat[0][3] = -ct
cmat[3][0] = -ct

cinv = np.linalg.inv(cmat)
# then we just ignore row 0 & column 0

om1 = np.sqrt(cinv[1][1]/ls)
om2 = np.sqrt(cinv[2][2]/lq)
om3 = np.sqrt(cinv[3][3]/lm)

gsq = np.sqrt(om1*om2)/2*cinv[1][2]/np.sqrt(cinv[1][1]*cinv[2][2])
gqm = np.sqrt(om2*om3)/2*cinv[2][3]/np.sqrt(cinv[2][2]*cinv[3][3])
gsm = np.sqrt(om1*om3)/2*cinv[1][3]/np.sqrt(cinv[1][1]*cinv[3][3])

# print(cmat*1e15)
# print(cinv)
print('oms ','omq ','omm')
print(om1/pi2/1e9,om2/pi2/1e9,om3/pi2/1e9)
print('gsq ','gqm ','gsm')
print(gsq/pi2/1e6,gqm/pi2/1e6,gsm/pi2/1e6)



