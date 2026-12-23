"""Reproduce cutoff scaling of the pure cubic gate, without QuTiP dependencies."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

from pathlib import Path
import csv
import numpy as np
from scipy.linalg import eigh_tridiagonal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
CUTOFFS = np.array([200, 400, 800, 1600, 3200, 6400])
C_VALUES = np.linspace(0, .2, 201)
PROBES = (.15, .18, .20)
plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
                     'font.size': 12, 'axes.labelsize': 14, 'legend.fontsize': 10,
                     'pdf.fonttype': 42})


def calculate(cutoff):
    levels = np.arange(0, cutoff, 3, dtype=float)
    n = levels[:-1]
    d = np.sqrt((n + 1) * (n + 2) * (n + 3))
    eigenvalues, eigenvectors = eigh_tridiagonal(np.zeros(len(levels)), d)
    states = eigenvectors @ (eigenvectors[0, :, None]
             * np.exp(-1j * eigenvalues[:, None] * C_VALUES))
    probabilities = abs(states)**2
    mean_n = np.sum(levels[:, None] * probabilities, axis=0)
    mean_n2 = np.sum(levels[:, None]**2 * probabilities, axis=0)
    qfi = 4 * (mean_n2 - mean_n**2)
    # Exact: -<X_pi/6^3> = -Im<a^3>/sqrt(2) in the vacuum sector.
    a3 = np.sum(states[:-1].conj() * d[:, None] * states[1:], axis=0)
    third_magnitude = -a3.imag / np.sqrt(2)
    return third_magnitude, qfi, mean_n, states



if __name__ == '__main__':
    fig, axes = plt.subplots(2, 1, figsize=(4.5, 6.1), sharex=True)
    for cutoff, color in zip(CUTOFFS, plt.cm.viridis(np.linspace(.05,.88,len(CUTOFFS)))):
        skew, qfi, mean_n, states = calculate(cutoff)
        print('N=%d: S(.20)=%.9g, QFI(.20)=%.9g'%(cutoff,skew[-1],qfi[-1]),flush=True)
        for ax, values in zip(axes,(skew,qfi)):
            keep=(C_VALUES>0)&(values>0)
            ax.plot(C_VALUES[keep],values[keep],color=color,label='N=%d'%cutoff)
    axes[0].set_ylabel(r'$\mathcal{S}_N=-\langle(\Delta X_{\pi/6})^3\rangle_N$')
    axes[1].set_ylabel(r'$F_{Q,N}=4\,\mathrm{Var}_N(n)$')
    for ax in axes:
        ax.set_yscale('log');ax.set_xlim(0,.2);ax.grid(alpha=.18)
    axes[0].legend(ncol=2);axes[1].set_xlabel('Trisqueezing parameter C')
    fig.tight_layout()
    fig.savefig(str(OUT/'01_skewness_qfi.pdf'))
