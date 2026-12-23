"""Lossless SNAIL-HBAR fixed-Ec flux-tuning test, standalone (NumPy, SciPy, Matplotlib, QuTiP).

Constant AC drive; nominal C=.1; nearest whole-cycle endpoint; binary powers
of the exact numerically integrated one-cycle propagator. No dissipation.
Original e2-fix model: linear AC quadratic term, full cubic/quartic flux terms,
no linear potential term, fixed charging energy calibrated at flux 0.418; flux-tuned SNAIL frequency.
Positive detuning here means (omega_c-omega_s)/(2*pi), in MHz.
The flux-drive frequency is retuned to 3*omega_c in each case.
Cutoff diagnostics include 1/4, 1/2 and 3/4-cycle micromotion samples.
Wigner states are rotated by the inverse fitted angle for visual comparison.
F means squared fidelity <ideal|rho|ideal>; ideal family uses N_HBAR levels.
Results stay in memory. Running this file opens the Wigner and cutoff figures.
No plots, states or summary files are saved automatically.
"""
import os
for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable]='1'
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.linalg import eigh
from scipy.sparse import csr_matrix, diags, eye, kron

# USER SETTINGS
CASES=['reference',1.26]
REFERENCE_FLUX=.418
REFERENCE_SNAIL_MHZ=6500.
NEW_HBAR_MHZ=6510.
N_SNAIL=50
N_HBAR=25
AC_AMPLITUDE=.05          # phi_ac amplitude / (2*pi)
TARGET_C=.1
TIME_SAMPLES=401
WORKERS=2
WIGNER_LIMIT=3.5
WIGNER_POINTS=281

TWOPI = 2 * np.pi
OMEGA_S = 6500 * TWOPI
OMEGA_C = 6501.4 * TWOPI
G = .35 * TWOPI
EJ = 800_000 * TWOPI
PERIOD = TWOPI / (3 * OMEGA_C)


def equilibrium_phase(flux):
    dc=flux*TWOPI
    return brentq(lambda phase: .1*np.sin(phase)-np.sin((dc-phase)/3),
                  0.,dc,xtol=1e-14)


def curvature(flux):
    phase=equilibrium_phase(flux)
    return .1*np.cos(phase)+np.cos((flux*TWOPI-phase)/3)/3


EC_MHZ=REFERENCE_SNAIL_MHZ**2/(8*(EJ/TWOPI)*curvature(REFERENCE_FLUX))


def snail_frequency_mhz(flux):
    return np.sqrt(8*EC_MHZ*(EJ/TWOPI)*curvature(flux))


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
        phim = equilibrium_phase(flux)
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


def partial_cycle_propagators(model, parameters):
    phases = np.array([.25,.5,.75,1.])
    propagators = np.empty((4,model.size,model.size),dtype=complex)
    rhs_calls = 0
    for first in range(0,model.size,128):
        last = min(first+128,model.size)
        width = last-first
        initial = np.zeros((model.size,width),dtype=complex)
        initial[np.arange(first,last),np.arange(width)] = 1

        def rhs(t,flat):
            entries = (model.coefficients(t,parameters) @ model.values
                       * np.exp(1j*model.transition_frequency*t))
            h = csr_matrix((entries,model.indices,model.indptr),
                           shape=(model.size,model.size))
            return (-1j*h.dot(flat.reshape(model.size,width))).ravel()

        result = solve_ivp(rhs,(0,PERIOD),initial.ravel(),method='DOP853',
                           atol=1e-12,rtol=1e-11,max_step=PERIOD/12,
                           t_eval=phases*PERIOD)
        if not result.success:
            raise RuntimeError(result.message)
        for j,phase in enumerate(phases):
            lab_phase = np.exp(-1j*model.harmonic*PERIOD*phase)
            propagators[j,:,first:last] = (lab_phase[:,None]
                * result.y[:,j].reshape(model.size,width))
        rhs_calls += result.nfev
    defect = float(np.linalg.norm(propagators[-1].conj().T @ propagators[-1]
                                  - np.eye(model.size),ord='fro'))
    if defect>1e-7:
        raise RuntimeError('Cycle unitarity defect too large: '+str(defect))
    return propagators,defect,rhs_calls


def sampled_integer_states(u,initial,cycles):
    result = np.repeat(initial[:,None],len(cycles),axis=1)
    counts = np.asarray(cycles,dtype=np.int64).copy()
    power = u
    while np.any(counts):
        selected = np.flatnonzero(counts & 1)
        if len(selected):
            result[:,selected] = power @ result[:,selected]
        counts >>= 1
        if np.any(counts):
            power = power @ power
    norms = np.linalg.norm(result,axis=0)
    drift = float(np.max(abs(norms-1)))
    if drift>1e-4:
        raise RuntimeError('Accumulated norm drift too large: '+str(drift))
    result /= norms[None,:]
    return result,drift


def simulate(case):
    global OMEGA_S, OMEGA_C, PERIOD
    if case=='reference':
        flux=REFERENCE_FLUX
        cavity=REFERENCE_SNAIL_MHZ+1.4
    else:
        cavity=NEW_HBAR_MHZ
        desired_snail=cavity-float(case)
        flux=brentq(lambda value:snail_frequency_mhz(value)-desired_snail,
                    .410,REFERENCE_FLUX,xtol=1e-14)
    OMEGA_S=snail_frequency_mhz(flux)*TWOPI
    OMEGA_C=cavity*TWOPI
    PERIOD=TWOPI/(3*OMEGA_C)
    detuning=(OMEGA_C-OMEGA_S)/TWOPI
    model = Model(N_SNAIL, N_HBAR)
    p = model.parameters(flux, AC_AMPLITUDE, TARGET_C)
    initial = model.initial_state(p)
    propagators, defect, calls = partial_cycle_propagators(model, p)
    counts = np.unique(np.rint(np.linspace(0, p['cycles'],TIME_SAMPLES)).astype(int))
    states, drift = sampled_integer_states(propagators[-1], initial, counts)
    final = states[:, -1].reshape(N_SNAIL, N_HBAR)
    rho = final.T @ final.conj()
    c, f, angle = TrisqueezeFit(N_HBAR).fit(rho)
    # Include intra-cycle samples in the cutoff check, not only period boundaries.
    times, ps, pc = [], [], []
    for phase, samples in [(0., states)] + [(q, propagators[j] @ states[:,:-1])
                                           for j,q in enumerate([.25,.5,.75])]:
        samples = samples / np.linalg.norm(samples,axis=0)[None,:]
        prob = abs(samples.T.reshape(-1,N_SNAIL,N_HBAR))**2
        times.append((counts if phase==0 else counts[:-1]+phase)*PERIOD)
        ps.append(prob.sum(axis=2));pc.append(prob.sum(axis=1))
    times=np.concatenate(times);order=np.argsort(times)
    ps=np.concatenate(ps)[order];pc=np.concatenate(pc)[order];times=times[order]
    result = dict(case=str(case),detuning_mhz=detuning,flux=flux,amplitude=AC_AMPLITUDE,
        snail_frequency_mhz=OMEGA_S/TWOPI,ec_mhz=EC_MHZ,
        cavity_frequency_mhz=OMEGA_C/TWOPI,cycle_period_us=PERIOD,
        target_C=TARGET_C,cycles=p['cycles'],time_us=p['time_us'],
        nominal_C=p['estimated_C_after_rounding'],fitted_C=c,fit_fidelity=f,
        rotation=angle,final_state=final,rho_hbar=rho,sample_times=times,
        snail_populations=ps,hbar_populations=pc,
        unitarity_defect=defect,norm_drift=drift)
    print('Case %s: flux %.9f, snail %.6f MHz, Delta %.4f MHz, T %.6f us, C %.5f, F %.5f' %
          (case,flux,OMEGA_S/TWOPI,detuning,p['time_us'],c,f),flush=True)
    return result


def state_panels(states, labels, output_name, columns=None):
    from pathlib import Path
    from qutip import Qobj, wigner
    from matplotlib.colors import TwoSlopeNorm
    from mpl_toolkits.axes_grid1 import ImageGrid
    import matplotlib.pyplot as plt
    grid=np.linspace(-3.5,3.5,281)
    values=[wigner(Qobj(rho),grid,grid,g=2) for rho in states]
    columns=columns or len(states);rows=(len(states)+columns-1)//columns
    low=min(v.min() for v in values);high=max(v.max() for v in values)
    norm=TwoSlopeNorm(vmin=min(low,-1e-8),vcenter=0,vmax=high)
    levels=np.r_[np.linspace(norm.vmin,0,101),np.linspace(0,high,101)[1:]]
    plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':15,'pdf.fonttype':42})
    fig=plt.figure(figsize=(4.1*columns,4.0*rows))
    axes=ImageGrid(fig,(.10,.12,.75,.82),nrows_ncols=(rows,columns),axes_pad=.10,
                   share_all=True,label_mode='L',cbar_mode='single',cbar_size='4%',cbar_pad=.12)
    for i,(ax,z,label) in enumerate(zip(axes,values,labels)):
        im=ax.contourf(grid,grid,z,levels=levels,cmap='bwr',norm=norm)
        for collection in im.collections:collection.set_edgecolor('face');collection.set_linewidth(.12)
        if label:ax.text(.04,.96,label,transform=ax.transAxes,va='top',fontsize=15)
        ax.set_aspect('equal');ax.set_xticks([-3,0,3]);ax.set_yticks([-3,0,3])
        if i//columns==rows-1:ax.set_xlabel(r'Re[$\alpha$]')
        if i%columns==0:ax.set_ylabel(r'Im[$\alpha$]')
    bar=fig.colorbar(im,cax=axes.cbar_axes[0],ticks=[low,0,high])
    bar.solids.set_rasterized(False);bar.solids.set_edgecolor('face')
    fig.savefig(str(Path(__file__).with_name(output_name)),bbox_inches='tight',pad_inches=.03)
    return fig

def aligned_state(rho, angle):
    phase=np.exp(1j*(angle%(2*np.pi/3))*np.arange(len(rho)))
    return phase[:,None]*rho*phase.conj()[None,:]

def main():
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:results=list(pool.map(simulate,CASES))
    states=[aligned_state(r['rho_hbar'],r['rotation']) for r in results]
    labels=[r'(%s) $phi_{dc}=%.4f$'%('ab'[i],r['flux']) for i,r in enumerate(results)]
    state_panels(states,labels,'04_frequency_compensation.pdf')
    plt.show()

if __name__=='__main__':main()
