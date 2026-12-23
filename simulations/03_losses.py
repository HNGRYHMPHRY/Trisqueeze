"""Lossless versus cycle-based Monte Carlo at the original 0.418 working point.

Collapse operator a/sqrt(T1); no HBAR loss. Nonunitary cycle propagator and
binary powers locate random survival-threshold crossings at cycle ends.
All final trajectory averages are reduced HBAR density matrices.
Original coarse DC-phase minimum is retained to match the previous good case.
Running this standalone file displays both states and their own ideal fits.
No automatic saving. Dependencies: NumPy, SciPy, Matplotlib, QuTiP.
"""
import os
from pathlib import Path
for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable]='1'
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
from scipy.sparse import csr_matrix,diags,eye,kron

# USER SETTINGS
N_SNAIL=50
N_HBAR=25
FLUX_DC=.418
AC_AMPLITUDE=.05
TARGET_C=.1
T1_US=20.
N_TRAJECTORIES=4096
SEED=314159

TWOPI = 2 * np.pi
OMEGA_S = 6500 * TWOPI
OMEGA_C = 6501.4 * TWOPI
G = .35 * TWOPI
EJ = 800_000 * TWOPI
PERIOD = TWOPI / (3 * OMEGA_C)


class Model:
    def __init__(self, ns, nc):
        self.ns, self.nc = ns, nc
        self.size = ns * nc
        a = diags(np.sqrt(np.arange(1, ns)), 1, shape=(ns, ns), format='csr')
        c = diags(np.sqrt(np.arange(1, nc)), 1, shape=(nc, nc), format='csr')
        self.a = kron(a, eye(nc), format='csr')
        self.c = kron(eye(ns), c, format='csr')
        x = self.a + self.a.T
        self.ops = [-G * ((self.a.T - self.a) @ (self.c.T - self.c)),
                    x @ x, x @ x @ x, x @ x @ x @ x]
        self.harmonic = (OMEGA_S * np.repeat(np.arange(ns), nc)
                         + OMEGA_C * np.tile(np.arange(nc), ns))
        pattern = sum(abs(op) for op in self.ops).tocsr()
        pattern.eliminate_zeros()
        self.indices, self.indptr = pattern.indices, pattern.indptr
        self.rows = np.repeat(np.arange(self.size), np.diff(self.indptr))
        self.values = np.array([
            np.asarray(op[self.rows, self.indices]).ravel() for op in self.ops])
        self.transition_frequency = (self.harmonic[self.rows]
                                     - self.harmonic[self.indices])

    def parameters(self, flux, amplitude, target):
        dc, ac = flux * TWOPI, amplitude * TWOPI
        grid = np.linspace(-.6 * TWOPI, 1.6 * TWOPI, 2001)
        phim = grid[np.argmin(-.1 * np.cos(grid) - 3 * np.cos((dc-grid)/3))]
        theta = (dc - phim) / 3
        e2 = .1 * np.cos(phim) + np.cos(theta) / 3
        phi0 = np.sqrt(OMEGA_S / (2 * EJ * e2))
        e3ac = np.cos(theta) / 27
        g3ac = EJ / 6 * e3ac * ac * phi0**3
        rate = abs(g3ac * (G / (OMEGA_S - OMEGA_C))**3) / 2
        raw_time = target / rate
        cycles = max(1, int(np.floor(raw_time / PERIOD + .5)))
        return dict(flux=float(flux), amplitude=float(amplitude), dc=dc, ac=ac,
                    phim=float(phim), theta=float(theta), phi0=float(phi0),
                    e2ac=float(-np.sin(theta) / 9), g3ac=float(g3ac),
                    rate=float(rate), raw_time_us=float(raw_time),
                    cycles=cycles, time_us=float(cycles * PERIOD),
                    estimated_C_after_rounding=float(rate * cycles * PERIOD))

    def coefficients(self, t, p, amplitude=True):
        flux_ac = p['ac'] * np.cos(3 * OMEGA_C * t) if amplitude else 0.
        theta = (p['dc'] + flux_ac - p['phim']) / 3
        phi0 = p['phi0']
        return np.array([1., EJ / 2 * p['e2ac'] * flux_ac * phi0**2,
                         EJ / 6 * (-.1 * np.sin(p['phim']) + np.sin(theta)/9)
                         * phi0**3,
                         EJ / 24 * (-.1 * np.cos(p['phim']) - np.cos(theta)/27)
                         * phi0**4])

    def initial_state(self, p):
        coeff = self.coefficients(0, p, amplitude=False)
        h = diags(self.harmonic, format='csr')
        for value, op in zip(coeff, self.ops):
            h = h + value * op
        return eigh(h.toarray(), subset_by_index=(0, 0))[1][:, 0].astype(complex)

    def cycle(self, p, tolerance=1e-11):
        # Columns evolve independently. Blocks limit the integrator's stage
        # arrays without removing any Hilbert-space levels or matrix elements.
        # At N=(40,20), one full-matrix DOP853 stage array alone is 156 MiB.
        u_interaction = np.empty((self.size, self.size), dtype=complex)
        rhs_calls = 0
        for first in range(0, self.size, 128):
            last = min(first + 128, self.size)
            width = last - first
            initial = np.zeros((self.size, width), dtype=complex)
            initial[np.arange(first, last), np.arange(width)] = 1

            def rhs(t, flat):
                values = self.coefficients(t, p) @ self.values
                values = values * np.exp(1j * self.transition_frequency * t)
                interaction_h = csr_matrix((values, self.indices, self.indptr),
                                           shape=(self.size, self.size))
                return (-1j * interaction_h.dot(
                    flat.reshape(self.size, width))).ravel()

            result = solve_ivp(rhs, (0, PERIOD), initial.ravel(),
                               method='DOP853', atol=tolerance / 10,
                               rtol=tolerance, max_step=PERIOD / 12,
                               t_eval=[PERIOD])
            if not result.success:
                raise RuntimeError(result.message)
            u_interaction[:, first:last] = result.y[:, -1].reshape(self.size, width)
            rhs_calls += result.nfev
        u = np.exp(-1j * self.harmonic * PERIOD)[:, None] * u_interaction
        defect = np.linalg.norm(u.conj().T @ u - np.eye(self.size), ord='fro')
        return u, float(defect), int(rhs_calls)

    def direct_cycle_state(self, initial, p, duration):
        def rhs(t, state):
            result = self.harmonic * state
            for value, op in zip(self.coefficients(t, p), self.ops):
                result = result + value * op.dot(state)
            return -1j * result
        result = solve_ivp(rhs, (0, duration), initial, method='DOP853',
                           atol=1e-12, rtol=1e-11, max_step=PERIOD / 32,
                           t_eval=[duration])
        if not result.success:
            raise RuntimeError(result.message)
        return result.y[:, -1]


def advance(u, initial, cycles):
    state, power = initial.copy(), u
    while cycles:
        if cycles & 1:
            state = power @ state
        cycles >>= 1
        if cycles:
            power = power @ power
    raw_norm = float(np.linalg.norm(state))
    return state / raw_norm, raw_norm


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


def no_jump_cycle(model, p):
    """Integrate H(t)-i*a.dag()*a/(2*T1), without normalizing columns."""
    u=np.empty((model.size,model.size),complex)
    decay=np.repeat(np.arange(N_SNAIL),N_HBAR)/(2*T1_US)
    for first in range(0,model.size,128):
        last=min(first+128,model.size);width=last-first
        initial=np.zeros((model.size,width),complex)
        initial[np.arange(first,last),np.arange(width)]=1
        def rhs(t,flat):
            values=model.coefficients(t,p) @ model.values
            values=values*np.exp(1j*model.transition_frequency*t)
            h=csr_matrix((values,model.indices,model.indptr),shape=(model.size,model.size))
            states=flat.reshape(model.size,width)
            return (-1j*h.dot(states)-decay[:,None]*states).ravel()
        result=solve_ivp(rhs,(0,PERIOD),initial.ravel(),method='DOP853',
                         atol=1e-12,rtol=1e-11,max_step=PERIOD/12,t_eval=[PERIOD])
        if not result.success:raise RuntimeError(result.message)
        u[:,first:last]=np.exp(-1j*model.harmonic*PERIOD)[:,None]*result.y[:,-1].reshape(model.size,width)
    return u


def binary_powers(u,cycles):
    powers=[u]
    while 2**len(powers)<=cycles:powers.append(powers[-1] @ powers[-1])
    return powers


def apply_count(powers,state,count):
    for j,power in enumerate(powers):
        if (count>>j)&1:state=power @ state
    return state


def cycle_monte_carlo(u,initial,cycles,jump_operator,ntraj,seed):
    """Exact no-jump propagation; random jump thresholds at cycle boundaries.

    Trajectories surviving to the endpoint share the same deterministic state.
    Only trajectories that jump need a binary search. Searches are batched.
    """
    powers=binary_powers(u,cycles)
    rng=np.random.RandomState(seed)
    thresholds=rng.uniform(0,1,ntraj)
    end=apply_count(powers,initial,cycles)
    survival=float(np.vdot(end,end).real)
    if not 0<survival<=1+1e-8:raise RuntimeError('Invalid no-jump survival probability')
    final=np.repeat((end/np.linalg.norm(end))[:,None],ntraj,axis=1)
    jumps=np.zeros(ntraj,int)
    ids=np.flatnonzero(thresholds>=survival)
    states=np.repeat(initial[:,None],len(ids),axis=1)
    remaining=np.full(len(ids),cycles,dtype=int)
    random_threshold=thresholds[ids].copy()
    while len(ids):
        advanced=np.zeros(len(ids),int)
        for bit in range(len(powers)-1,-1,-1):
            block=1<<bit
            selected=np.flatnonzero(advanced+block<=remaining)
            if not len(selected):continue
            candidate=powers[bit] @ states[:,selected]
            norm2=np.sum(abs(candidate)**2,axis=0)
            good=norm2>random_threshold[selected]
            accepted=selected[good]
            states[:,accepted]=candidate[:,good];advanced[accepted]+=block
        remaining-=advanced
        crossing=np.flatnonzero(remaining>0)
        if len(crossing):
            # The first cycle crossing the survival threshold ends in a jump.
            jumped=jump_operator.dot(powers[0] @ states[:,crossing])
            jumped/=np.linalg.norm(jumped,axis=0)[None,:]
            states[:,crossing]=jumped
            remaining[crossing]-=1;jumps[ids[crossing]]+=1
            random_threshold[crossing]=rng.uniform(0,1,len(crossing))
        done=np.flatnonzero(remaining==0)
        if len(done):final[:,ids[done]]=states[:,done]/np.linalg.norm(states[:,done],axis=0)[None,:]
        keep=np.flatnonzero(remaining>0)
        ids=ids[keep];states=states[:,keep];remaining=remaining[keep]
        random_threshold=random_threshold[keep]
        print('Unfinished trajectories:',len(ids),flush=True)
    return final,jumps,survival


def reduced_hbar(final):
    psi=final.T.reshape(-1,N_SNAIL,N_HBAR)
    return np.einsum('tsi,tsj->ij',psi,psi.conj(),optimize=True)/len(psi)


def calculate():
    model=Model(N_SNAIL,N_HBAR)
    p=model.parameters(FLUX_DC,AC_AMPLITUDE,TARGET_C)
    initial=model.initial_state(p)
    print('Computing unitary and no-jump cycle propagators...',flush=True)
    u,defect,_=model.cycle(p)
    pure,norm=advance(u,initial,p['cycles'])
    rho_lossless=reduced_hbar(pure[:,None])
    nonunitary=no_jump_cycle(model,p)
    final,jumps,survival=cycle_monte_carlo(nonunitary,initial,p['cycles'],
                                        model.a/np.sqrt(T1_US),N_TRAJECTORIES,SEED)
    rho_lossy=reduced_hbar(final)
    fitter=TrisqueezeFit(N_HBAR)
    fits=np.array([fitter.fit(rho) for rho in [rho_lossless,rho_lossy]])
    c,f,angle=fits[1]
    ideal=fitter.v @ (np.exp(-1j*c*fitter.e)*fitter.vacuum)
    ideal*=np.exp(-1j*angle*np.arange(N_HBAR))
    psi=final.T.reshape(-1,N_SNAIL,N_HBAR)
    scores=np.sum(abs(np.einsum('c,tsc->ts',ideal.conj(),psi))**2,axis=1)
    assert abs(scores.mean()-f)<1e-10
    se=float(scores.std(ddof=1)/np.sqrt(N_TRAJECTORIES))
    probabilities=abs(psi)**2
    print('Duration %.9f us; %d cycles'%(p['time_us'],p['cycles']),flush=True)
    print('Fits [C, squared fidelity, rotation]:',fits,flush=True)
    print('Lossy fidelity sampling SE:',se,flush=True)
    print('No-jump probability:',survival,'trajectories with jumps:',np.count_nonzero(jumps),
          'total jumps:',jumps.sum(),flush=True)
    print('Purities:',[np.trace(r@r).real for r in [rho_lossless,rho_lossy]],flush=True)
    return dict(rho_lossless=rho_lossless,rho_lossy=rho_lossy,fits=fits,
        time_us=p['time_us'],cycles=p['cycles'],ntraj=N_TRAJECTORIES,T1_us=T1_US,
        survival=survival,jump_counts=jumps,fidelity_sampling_se=se,seed=SEED,
        unitarity_defect=defect,lossless_norm=norm,
        final_snail_top3=probabilities[:,-3:,:].sum(axis=(1,2)).mean(),
        final_hbar_top3=probabilities[:,:,-3:].sum(axis=(1,2)).mean())


def plot_results(result):
    from qutip import Qobj,wigner
    from matplotlib.colors import TwoSlopeNorm
    from mpl_toolkits.axes_grid1 import ImageGrid
    x=np.linspace(-3.5,3.5,281)
    plots=[]
    for rho,fit in zip([result['rho_lossless'],result['rho_lossy']],result['fits']):
        c,f,angle=fit
        phase=np.exp(1j*(angle%(2*np.pi/3))*np.arange(N_HBAR))
        aligned=phase[:,None]*rho*phase.conj()[None,:]
        plots.append(wigner(Qobj(aligned),x,x,g=2))
    plt.rcParams.update({'font.size':20})
    fig=plt.figure(figsize=(11,5))
    axes=ImageGrid(fig,(.09,.15,.74,.78),nrows_ncols=(1,2),axes_pad=.16,
                   share_all=True,label_mode='L',cbar_mode='single',cbar_size='4%',cbar_pad=.24)
    low=min(w.min() for w in plots);high=max(w.max() for w in plots)
    norm=TwoSlopeNorm(vmin=min(low,-1e-5),vcenter=0,vmax=high)
    levels=np.r_[np.linspace(norm.vmin,0,101),np.linspace(0,high,101)[1:]]
    for i,(ax,w) in enumerate(zip(axes,plots)):
        im=ax.contourf(x,x,w,levels=levels,cmap='bwr',norm=norm)
        for collection in im.collections:
            collection.set_edgecolor('face');collection.set_linewidth(.12)
        ax.text(.04,.95,('Lossless' if i==0 else r'Lossy: $T_1=20\,\mu$s'),
                transform=ax.transAxes,va='top',fontsize=18)
        ax.set_xticks([-3,0,3]);ax.set_yticks([-3,0,3])
        ax.set_xlabel(r'$\mathrm{Re}[\alpha]$')
        if i%2==0:ax.set_ylabel(r'$\mathrm{Im}[\alpha]$')
    bar=fig.colorbar(im,cax=axes.cbar_axes[0],label=r'$W(\alpha)$')
    bar.set_ticks([low,0,high/2,high])
    if bar.solids is not None:
        bar.solids.set_rasterized(False);bar.solids.set_edgecolor('face')
    fig.savefig(str(Path(__file__).with_name("03_losses.pdf")),bbox_inches="tight",pad_inches=.03)
    plt.show()


if __name__=='__main__':
    plot_results(calculate())
