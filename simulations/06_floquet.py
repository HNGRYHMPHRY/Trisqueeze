import numpy as np
TWOPI=2*np.pi
class TrisqueezeFit:
    """Same ideal family and grids as the earlier fitter, evaluated in batches."""
    def __init__(self, cutoff):
        a = np.diag(np.sqrt(np.arange(1, cutoff)), 1)
        generator = np.linalg.matrix_power(a, 3) + np.linalg.matrix_power(a.T, 3)
        self.e, self.v = np.linalg.eigh(generator)
        self.vacuum = self.v[0, :].conj()
        self.support = np.arange(0, cutoff, 3)
        self.c_grid = np.linspace(0, .2, 200)
        self.angle_grid = np.linspace(0, TWOPI, 181, endpoint=False)
        self.coarse_states = self.family(self.c_grid, self.angle_grid)

    def family(self, cs, angles):
        cubic = (self.v @ (np.exp(-1j * self.e[:, None] * cs[None, :])
                           * self.vacuum[:, None])).T[:, self.support]
        phases = np.exp(-1j * angles[:, None] * self.support[None, :])
        return cubic[:, None, :] * phases[None, :, :]

    def fit(self, rho):
        block = rho[np.ix_(self.support, self.support)]
        def best(states):
            values = np.einsum('cai,ij,caj->ca', states.conj(), block, states,
                               optimize=True).real
            index = np.unravel_index(np.argmax(values), values.shape)
            return index, float(values[index])
        (ci, ai), _f = best(self.coarse_states)
        c, angle = self.c_grid[ci], self.angle_grid[ai]
        dc = self.c_grid[1] - self.c_grid[0]
        da = TWOPI / len(self.angle_grid)
        fine_cs = np.linspace(max(0, c-dc), min(.2, c+dc), 101)
        fine_angles = np.linspace(angle-da, angle+da, 101)
        (ci, ai), f = best(self.family(fine_cs, fine_angles))
        return float(fine_cs[ci]), f, float(fine_angles[ai] % TWOPI)

"""Dash the most ideal-trisqueeze-like parts of the three Shirley bands."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT=Path(__file__).resolve().parent


def calculate_fits(data):
    N=int(data['N']);M=int(data['M']);fitter=TrisqueezeFit(N)
    fits=np.empty((len(data['amplitudes']),3,3))
    for i,A in enumerate(data['amplitudes']):
        for band in range(3):
            psi=data['coefficients'][i,:,band].reshape(2*M+1,N).sum(0)
            psi/=np.linalg.norm(psi);block=psi[fitter.support]
            def best(family):
                score=abs(np.einsum('cai,i->ca',family.conj(),block,optimize=True))**2
                index=np.unravel_index(np.argmax(score),score.shape)
                return index,float(score[index])
            (ci,ai),_=best(fitter.coarse_states)
            c=fitter.c_grid[ci];angle=fitter.angle_grid[ai]
            dc=fitter.c_grid[1]-fitter.c_grid[0];da=2*np.pi/len(fitter.angle_grid)
            cs=np.linspace(max(0,c-dc),min(.2,c+dc),101)
            angles=np.linspace(angle-da,angle+da,101)
            (ci,ai),f=best(fitter.family(cs,angles))
            fits[i,band]=[cs[ci],f,angles[ai]%(2*np.pi)]
        if i%30==0:print('Fit A={:.4f}: F={}, selected band={}'.format(A,fits[i,:,1],int(np.argmax(fits[i,:,1]))),flush=True)
    np.savez_compressed(str(OUT/'shirley_trisqueeze_path_fits.npz'),fits=fits)
    return fits


def draw_shirley_path():
    with np.load(str(OUT/'shirley_spectrum.npz')) as h:data={k:h[k].copy() for k in h.files}
    cache=OUT/'shirley_trisqueeze_path_fits.npz'
    if cache.exists():
        with np.load(str(cache)) as h:fits=h['fits'].copy()
    else:fits=calculate_fits(data)
    A=data['amplitudes'];e=data['energies_MHz'];selected=np.argmax(fits[:,:,1],axis=1)
    print('Branch switches:',[(float(A[i]),int(selected[i])) for i in range(1,len(A)) if selected[i]!=selected[i-1]],flush=True)
    with (OUT/'shirley_trisqueeze_path.csv').open('w',newline='') as h:
        w=csv.writer(h);w.writerow(['amplitude','band','fitted_C','squared_fit_fidelity','rotation','dashed'])
        for i,a in enumerate(A):
            for j in range(3):w.writerow([a,j,*fits[i,j],int(selected[i]==j and not .025<=a<=.035)])
    plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':14,'axes.labelsize':18,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(6.4,4))
    # Style intervals between samples, with a solid interval from (a) to (b).
    legend_handles=[]
    for j,color,label in zip(range(3),['#b22255','#355f8d','#21918c'],[r'$|u_0\rangle$',r'$|u_3\rangle$',r'$|u_6\rangle$']):
        y=e[:,j]-e[0,0]
        mask=(selected[:-1]==j)&~((A[:-1]>=.025-1e-12)&(A[1:]<=.035+1e-12))
        boundaries=np.r_[0,np.flatnonzero(mask[1:]!=mask[:-1])+1,len(A)-1]
        for first,last in zip(boundaries[:-1],boundaries[1:]):
            ax.plot(A[first:last+1],y[first:last+1],color=color,lw=2,
                    ls=(0,(4,2)) if mask[first] else '-')
        legend_handles.append(Line2D([],[],color=color,lw=2,ls='-',label=label))
    for amp,label in ((.025,'(a)'),(.035,'(b)')):
        i=int(np.argmin(abs(A-amp)))
        ax.plot(A[i],e[i,0]-e[0,0],'o',color='#b22255',ms=6)
        ax.annotate(label,(A[i],e[i,0]-e[0,0]),xytext=(-13,-22),textcoords='offset points',fontsize=14)
        ax.axvline(A[i],ls=':',lw=.8,color='gray',alpha=.65)
    ax.plot(A[0],0,'o',mfc='white',mec='black',mew=1.2,ms=7,zorder=8)
    ax.annotate('Start',(A[0],0),xytext=(.005,-9),textcoords='data',fontsize=11,
                arrowprops=dict(arrowstyle='->',color='black',lw=.8))
    ax.set_xlabel(r'Flux-drive amplitude $A=\phi_{\rm ac}/(2\pi)$',fontsize=16)
    ax.set_ylabel(r'$[\epsilon-\epsilon_0(0)]/(2\pi)$ (MHz)',fontsize=15)
    ax.legend(handles=legend_handles,loc='lower left',fontsize=11);ax.grid(alpha=.18)
    fig.tight_layout()
    fig.savefig(str(OUT/'06_floquet_spectrum.pdf'))
    fig.savefig(str(OUT/'shirley_three_bands.png'),dpi=170)



"""Article assets for the user's monochromatic cubic-pump Hamiltonian.
Shirley matrix: 50 oscillator levels, Fourier indices -18..18.
Cached coupled dynamics are from the separate full SNAIL-HBAR Hamiltonian.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import csv,json,time
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from scipy.sparse import kron,diags,csr_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from mpl_toolkits.axes_grid1 import ImageGrid
from qutip import Qobj,wigner

ROOT=Path(__file__).resolve().parent
OUT=ROOT
N=50;M=18
AMPS=np.linspace(0,.06,121)
FD=19504.2
G3=-15.3906226358191
G4=.3230418866601235
DRIVE_PER_A=3.078394999569238/.05


def calculate():
    a=np.diag(np.sqrt(np.arange(1,N)),1);X=a+a.T
    X3=X@X@X;X4=X3@X
    h0=6500*np.diag(np.arange(N))+G3*X3+G4*X4
    eye=np.eye(2*M+1)
    base=np.kron(eye,h0)+np.kron(np.diag(np.arange(-M,M+1)*FD),np.eye(N))
    off=diags([np.ones(2*M),np.ones(2*M)],[-1,1],shape=(2*M+1,2*M+1))
    deriv=kron(off,csr_matrix(DRIVE_PER_A/2*X3),format='csr')
    drive=deriv.toarray()
    old=None;energies=[];vectors=[];bs=[];edge=[];overlaps=[]
    start=time.time()
    for i,A in enumerate(AMPS):
        e,v=eigh(base+A*drive,subset_by_value=(-100,150),check_finite=False)
        if old is None:
            order=np.argsort(e)[:3]
            ground=eigh(h0,subset_by_index=(0,0))[1][:,0]
            candidate=np.zeros((2*M+1)*N);candidate[M*N:(M+1)*N]=ground
            assert np.argmax(abs(v.conj().T@candidate))==order[0]
            ov=1.
        else:
            score=abs(old.conj().T@v)**2
            rows,cols=linear_sum_assignment(-score)
            order=cols[np.argsort(rows)];ov=float(min(score[np.arange(3),order]))
        selected=v[:,order];old=selected
        coupling=abs(v.conj().T@(deriv@selected[:,0]))
        gaps=abs(e-e[order[0]])
        b=np.zeros(len(e));valid=np.arange(len(e))!=order[0]
        b[valid]=coupling[valid]/(2*np.pi*gaps[valid]**2)
        bs.append(max(b));energies.append(e[order]);vectors.append(selected)
        edge.append(np.sum(abs(selected.reshape(2*M+1,N,3)[[0,-1]])**2,axis=(0,1)))
        overlaps.append(ov)
        if i%20==0:print('Shirley A={:.4f}, gap {:.6f} MHz, wall {:.1f}s'.format(A,e[order[1]]-e[order[0]],time.time()-start),flush=True)
    np.savez_compressed(str(OUT/'shirley_spectrum.npz'),amplitudes=AMPS,energies_MHz=energies,
                        coefficients=vectors,B_us=bs,Fourier_edge=edge,tracking_overlap=overlaps,N=N,M=M)


def wigner_figure(states,labels,filename,limit=4):
    grid=np.linspace(-limit,limit,281)
    images=[wigner(Qobj(rho),grid,grid,g=2) for rho in states]
    lo=min(w.min() for w in images);hi=max(w.max() for w in images)
    levels=np.r_[np.linspace(lo,0,101),np.linspace(0,hi,101)[1:]]
    fig=plt.figure(figsize=(4.5*len(states),4.5))
    axes=ImageGrid(fig,(.08,.16,.79,.79),nrows_ncols=(1,len(states)),axes_pad=.12,
                   share_all=True,label_mode='L',cbar_mode='single',cbar_size='4%',cbar_pad=.12)
    for ax,W,label in zip(axes,images,labels):
        im=ax.contourf(grid,grid,W,levels=levels,cmap='bwr',norm=TwoSlopeNorm(vmin=lo,vcenter=0,vmax=hi))
        for c in im.collections:c.set_edgecolor('face');c.set_linewidth(.12)
        ax.text(.97,.97,label,transform=ax.transAxes,va='top',ha='right',fontsize=16)
        ax.set_aspect('equal');ax.set_xticks([-3,0,3]);ax.set_yticks([-3,0,3])
        ax.set_xlabel(r'$\mathrm{Re}[\alpha]$')
    axes[0].set_ylabel(r'$\mathrm{Im}[\alpha]$')
    bar=fig.colorbar(im,cax=axes.cbar_axes[0],ticks=[lo,0,hi])
    bar.ax.set_yticklabels(['{:.3f}'.format(lo),'0','{:.3f}'.format(hi)])
    if bar.solids is not None:bar.solids.set_rasterized(False);bar.solids.set_edgecolor('face')
    fig.savefig(str(OUT/(filename+'.pdf')),bbox_inches='tight',pad_inches=.025)
    fig.savefig(str(OUT/(filename+'.png')),dpi=160,bbox_inches='tight',pad_inches=.025)


def plots():
    with np.load(str(OUT/'shirley_spectrum.npz')) as h:d={k:h[k].copy() for k in h.files}
    A=d['amplitudes'];e=d['energies_MHz'];gap=e[:,1]-e[:,0]
    scope=A<=.05+1e-12
    i=int(np.argmin(np.where(scope,gap,np.inf)))
    scales=np.pi*np.sqrt(np.maximum(A*(.05-A),0))*d['B_us']
    report=dict(N=N,M=M,minimum_gap_MHz=float(gap[i]),minimum_gap_A=float(A[i]),
                sin2_ramp_scale_us=float(max(scales[scope])),
                max_Fourier_edge=float(d['Fourier_edge'][scope].max()),
                minimum_tracking_overlap=float(min(d['tracking_overlap'])))
    print(report,flush=True)
    states=[];stateinfo=[]
    for amp in (.025,.035):
        j=int(np.argmin(abs(A-amp)))
        c=d['coefficients'][j,:,0].reshape(2*M+1,N)
        psi=c.sum(axis=0);psi/=np.linalg.norm(psi)
        states.append(np.outer(psi,psi.conj()))
        stateinfo.append(dict(A=float(A[j]),epsilon_MHz=float(e[j,0]),
                              mean_n=float(np.arange(N)@abs(psi)**2),vacuum_weight=float(abs(psi[0])**2)))
    report['marked_states']=stateinfo
    (OUT/'shirley_summary.json').write_text(json.dumps(report,indent=2))
    draw_shirley_path()
    wigner_figure(states,[r'(a) $A=0.025$',r'(b) $A=0.035$'],'06_floquet_states',4)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':14,'axes.labelsize':18,'pdf.fonttype':42})
    if not (OUT/'shirley_spectrum.npz').exists():calculate()
    plots()
