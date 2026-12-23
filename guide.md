# Eight manuscript simulation studies

Only the eight Python files below and their nine manuscript figure PDFs are in
`simulations/`. There are no saved data, helper files or duplicate plot versions.
Each Python file contains its own calculation and required helper functions.
Manuscript locations refer to `view v2.pdf`; pages count from the first PDF page.

| # | Python file in simulations/ | Manuscript location | Figure PDF(s) |
|---|---|---|---|
| 1 | `01_skewness_qfi.py` | Sec. V, Fig. 3; cutoff discussion in Appendix SIV | `01_skewness_qfi.pdf` |
| 2 | `02_flux_sweep.py` | Sec. VI, Table I and Fig. 4 | `02_flux_sweep.pdf` |
| 3 | `03_losses.py` | Sec. VI, Fig. 5 | `03_losses.pdf` |
| 4 | `04_frequency_compensation.py` | Sec. VIII, Fig. 9 | `04_frequency_compensation.pdf` |
| 5 | `05_four_phase_echo.py` | Appendix SIII, Figs. 2-3 and Table II | `05_echo_dynamics.pdf`, `05_echo_states.pdf` |
| 6 | `06_floquet.py` | Appendix SV, Figs. 6-7 | `06_floquet_spectrum.pdf`, `06_floquet_states.pdf` |
| 7 | `07_constant_vs_ramp.py` | Appendix SV(c), Fig. 8 | `07_constant_vs_ramp.pdf` |
| 8 | `08_circuit_quantization.py` | Sec. VII, Table III and Eq. (15); Appendix SVI | No figure: this code prints circuit parameters and couplings. |

1. **Moments:** computes the ideal cubic-gate state for N=200,400,800,1600,3200,6400;
   plots the third central moment and phase QFI against C on logarithmic y axes.
2. **Flux sweep:** simulates the nine manuscript table points from 0.370 to 0.430,
   using a bare 3-omega-c pump. Prints the C/fidelity table and plots the three selected
   HBAR states with the ideal state fitted to 0.418.
3. **Loss:** compares lossless dynamics with 4096 Monte Carlo trajectories at 0.418,
   with SNAIL T1=20 microseconds, cycle-end jumps and no HBAR loss.
4. **Compensation:** fixes Ec, moves HBAR to 6510 MHz, and compares the original
   reference with the chosen 1.26 MHz residual-detuning case.
5. **Echo:** tests ideal dressed-mode pi/2 kicks, with 1,2,5,10,20,50,100 cycles/block;
   plots fitted C/fidelity over time and the states at their first peaks.
6. **Floquet:** calculates the Shirley matrix for 50 SNAIL levels and Fourier
   indices -18 to 18, tracks three bands and plots states across the avoided crossing.
7. **Ramp:** computes its own constant-drive reference, integrates sin-squared ramps
   of about 0.05 and 0.15 microseconds, then advances the holds by cycle powers.
   All three pulses have the same integrated flux envelope area.
8. **Circuit:** performs BVD conversion and capacitance-matrix quantization for
   SNAIL-HBAR-transmon; prints frequencies and the three coupling strengths.

Run a file directly with Python. Numerical settings and Hamiltonians are retained
from the original studies; shared functions are embedded so there are no local
module dependencies. No input simulation data are required. Calculations may take
substantial time. The Floquet script generates its own numerical intermediate files.

Recorded environment: Python 3.7.3, NumPy 1.21.6, SciPy 1.7.3, Matplotlib 3.5.3,
QuTiP 4.7.6. The circuit script needs only NumPy.
`fit_fidelity` denotes the manuscript F-squared. Coupled dynamics use 50x25 levels,
g/2pi=0.35 MHz and flux amplitude 0.05. The circuit calculation independently gives
g_sm/2pi about 0.25 MHz. Finite-cutoff results at 0.390/0.399 retain the manuscript caveat.

The PDFs are the preserved manuscript figures. Regenerated plots may have different
cosmetic spacing, but use the same states and physical models.
