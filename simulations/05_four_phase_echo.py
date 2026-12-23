"""Lossless SNAIL-HBAR nine-flux study, standalone (NumPy, SciPy, Matplotlib, QuTiP).

Constant AC drive; nominal C=.1; nearest whole-cycle endpoint; binary powers
of the exact numerically integrated one-cycle propagator. No dissipation.
Original e2-fix model: linear AC quadratic term, full cubic/quartic flux terms,
no linear potential term, fixed bare SNAIL/HBAR frequencies via variable Ec.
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
from scipy.linalg import eigh
from scipy.sparse import csr_matrix, diags, eye, kron

# USER SETTINGS
FLUXES=[.370,.380,.390,.399,.405,.410,.418,.420,.430]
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


def simulate(flux):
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
    result = dict(flux=flux,amplitude=AC_AMPLITUDE,
        target_C=TARGET_C,cycles=p['cycles'],time_us=p['time_us'],
        nominal_C=p['estimated_C_after_rounding'],fitted_C=c,fit_fidelity=f,
        rotation=angle,final_state=final,rho_hbar=rho,sample_times=times,
        snail_populations=ps,hbar_populations=pc,
        unitarity_defect=defect,norm_drift=drift)
    print('DC %.3f: %d cycles, T=%.6f us, C=%.5f, F=%.5f' %
          (flux,p['cycles'],p['time_us'],c,f),flush=True)
    return result


FLUX=.418
def electrical_phase_rotation(model):
    # Passive normal modes of the number-conserving part of the linear circuit.
    theta = 0.5 * np.arctan2(2 * G, OMEGA_C - OMEGA_S)
    electrical = np.cos(theta) * model.a - np.sin(theta) * model.c
    number = electrical.T @ electrical
    rotation = np.zeros((model.size, model.size), dtype=complex)
    total = (np.repeat(np.arange(model.ns), model.nc)
             + np.tile(np.arange(model.nc), model.ns))
    for n in range(model.ns + model.nc - 1):
        indices = np.flatnonzero(total == n)
        eigenvalues, eigenvectors = eigh(number[indices][:, indices].toarray())
        rotation[np.ix_(indices, indices)] = (
            (eigenvectors * np.exp(-0.5j * np.pi * eigenvalues)) @ eigenvectors.T
        )
    return rotation

"""Find the first resolved fitted-C peak of four-phase dressed SNAIL echoes."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from qutip import Qobj, wigner
from scipy.signal import find_peaks


BLOCK_CYCLES = (1, 2, 5, 10, 20, 50, 100)
SAMPLES = 301
PEAK_PROMINENCE = .002
SAVE_FIGURES = True


def four_phase_operator(u, frames, cycles_per_frame):
    block = np.linalg.matrix_power(u, cycles_per_frame)
    pattern = block
    for frame in frames[1:]:
        pattern = (frame.conj().T @ block @ frame) @ pattern
    return pattern


def trace_samples(pattern, initial, counts, fitter):
    states, drift = sampled_integer_states(pattern, initial, counts)
    joint = states.T.reshape(-1, N_SNAIL, N_HBAR)
    rho = joint.transpose(0, 2, 1) @ joint.conj()
    fit = np.array([fitter.fit(state) for state in rho])
    purity = np.einsum("tij,tji->t", rho, rho).real
    return fit, purity, rho, joint, drift


def wigner_panel(label, time, fit, rho, grid):
    c, fidelity, angle = fit
    phase = np.exp(1j * angle * np.arange(N_HBAR))
    aligned = phase[:, None] * rho * phase.conj()[None, :]
    return label, time, c, fidelity, wigner(Qobj(aligned), grid, grid, g=2)


def plot_wigner_panels(panels, grid):
    norm = TwoSlopeNorm(vmin=min(-1e-5, *(w.min() for *_, w in panels)),
                        vcenter=0, vmax=max(w.max() for *_, w in panels))
    columns = min(4, len(panels))
    rows = (len(panels) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(12, 3.45 * rows),
                             squeeze=False, constrained_layout=True)
    for index, (ax, (label, time, c, fidelity, values)) in enumerate(zip(axes.flat, panels)):
        image = ax.pcolormesh(grid, grid, values, cmap="bwr", norm=norm, shading="auto")
        ax.set(title="%s · %.3f µs\n$C$ = %.4f, $F$ = %.4f" % (label, time, c, fidelity),
               xlabel=r"Re$(\alpha)$", aspect="equal")
        if index % columns == 0:
            ax.set_ylabel(r"Im$(\alpha)$")
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    colorbar = fig.colorbar(image, ax=list(axes.flat[:len(panels)]),
                            label=r"$W(\alpha)$", shrink=.82)
    positive_ticks = [tick for tick in colorbar.get_ticks() if 0 < tick <= norm.vmax]
    negative_ticks = np.linspace(norm.vmin, 0, 3, endpoint=False)
    ticks = np.r_[negative_ticks, 0., positive_ticks]
    colorbar.set_ticks(ticks)
    colorbar.set_ticklabels([format(tick, ".3g") for tick in ticks])
    return fig


def main():
    model = Model(N_SNAIL, N_HBAR)
    params = model.parameters(FLUX, AC_AMPLITUDE, TARGET_C)
    stop = 3 * params["cycles"]
    initial = model.initial_state(params)
    print("Integrating one shared pump cycle.", flush=True)
    u, defect, _ = model.cycle(params)
    rotation = electrical_phase_rotation(model)
    frames = [np.eye(model.size), rotation, rotation @ rotation]
    frames.append(frames[-1] @ rotation)
    fitter = TrisqueezeFit(N_HBAR)
    fig, (strength_ax, fidelity_ax, legend_ax) = plt.subplots(
        3, 1, figsize=(8.4, 5.8), sharex=True, constrained_layout=True,
        gridspec_kw={"height_ratios": [1, 1, .32]})
    axes = (strength_ax, fidelity_ax)
    legend_ax.set_axis_off()
    fig.suptitle("Four-phase dressed-mode cycling")
    grid = np.linspace(-3.5, 3.5, 241)
    panels = []
    print("One-cycle unitarity defect %.3g." % defect, flush=True)
    colors = plt.get_cmap("plasma")(np.linspace(.08, .88, len(BLOCK_CYCLES)))
    for block, color in zip(BLOCK_CYCLES, colors):
        period = 4 * block * PERIOD
        counts = np.unique(np.rint(np.linspace(0, stop // (4 * block), SAMPLES)).astype(int))
        pattern = four_phase_operator(u, frames, block)
        fit, _, _, joint, drift = trace_samples(pattern, initial, counts, fitter)
        time = counts * period
        label = "%d cycle%s/block" % (block, "" if block == 1 else "s")
        lines = [ax.plot(time, values, label=label, color=color)[0] for ax, values in
                 zip(axes, (fit[:, 0], fit[:, 1]))]
        edge_s = (abs(joint[:, -3:, :])**2).sum(axis=(1, 2)).max()
        edge_h = (abs(joint[:, :, -3:])**2).sum(axis=(1, 2)).max()
        peaks, _ = find_peaks(fit[:, 0], prominence=PEAK_PROMINENCE)
        if not len(peaks):
            print("%s: no resolved peak by %.6f us" % (label, time[-1]), flush=True)
            continue
        first = peaks[0]
        refined = np.arange(counts[first - 1], counts[first + 1] + 1)
        fine_fit, fine_purity, rho, fine_joint, fine_drift = trace_samples(
            pattern, initial, refined, fitter)
        i = int(np.argmax(fine_fit[:, 0]))
        t = refined[i] * period
        c, f = fine_fit[i, :2]
        p_s = (abs(fine_joint[i, -3:, :])**2).sum()
        p_h = (abs(fine_joint[i, :, -3:])**2).sum()
        print("%s: first peak t=%.9f us, cycles=%d, C=%.8f, F=%.8f, purity=%.8f"
              % (label, t, refined[i] * 4 * block, c, f, fine_purity[i]), flush=True)
        print("  peak top3 S=%.4g H=%.4g; max sampled top3 S=%.4g H=%.4g; drift=%.3g"
              % (p_s, p_h, edge_s, edge_h, max(drift, fine_drift)), flush=True)
        for ax, line, y in zip(axes, lines, (c, f)):
            ax.scatter(t, y, marker="*", s=110, color=line.get_color(), zorder=4)
        panels.append(wigner_panel(label, t, fine_fit[i], rho[i], grid))
    for ax, ylabel in zip(axes, ("Fitted $C$", "Squared fit fidelity")):
        ax.set_ylabel(ylabel)
        ax.grid(alpha=.23)
    handles, labels = strength_ax.get_legend_handles_labels()
    columns = 4
    order = [index for column in range(columns)
             for index in range(column, len(labels), columns)]
    legend_ax.legend([handles[index] for index in order], [labels[index] for index in order],
                     ncol=columns, loc="center", fontsize=9, frameon=False)
    fidelity_ax.tick_params(labelbottom=True)
    fidelity_ax.set_xlabel("Time (µs)")
    baseline_count = params["cycles"]
    baseline_fit, _, baseline_rho, _, _ = trace_samples(u, initial, [baseline_count], fitter)
    panels.append(wigner_panel("No phase kicks", baseline_count * PERIOD,
                               baseline_fit[0], baseline_rho[0], grid))
    wfig = plot_wigner_panels(panels, grid)
    if SAVE_FIGURES:
        wfig.savefig(Path(__file__).with_name("05_echo_states.pdf"), dpi=200)
        fig.savefig(Path(__file__).with_name("05_echo_dynamics.pdf"), dpi=200)
    plt.show()


if __name__ == "__main__":
    main()
