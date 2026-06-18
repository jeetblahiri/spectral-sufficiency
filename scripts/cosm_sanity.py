"""H1 sanity: a 10 Hz rhythm must EMERGE as the oscillator crosses its Hopf bifurcation
(μ: negative -> positive). This is the physics no transformer can be asked to produce.

  PYTHONPATH=. python scripts/cosm_sanity.py
"""
import numpy as np

from eegfm.cosm.generator import band_power, simulate

fs = 200.0
print("single oscillator, f0=10 Hz, sweep mu across the Hopf bifurcation:")
print(f"{'mu':>6} {'alpha_power(8-13)':>18} {'rel_alpha':>10} {'rms':>8}")
for mu in [-8, -4, -2, -1, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0]:
    z = simulate([mu], [10.0], sigma=0.1, T=20.0, fs=fs, seed=0)
    x = z[:, 0].real
    ap = band_power(x, fs, 8, 13)
    tot = band_power(x, fs, 1, 45) + 1e-12
    print(f"{mu:>6.1f} {ap:>18.4f} {ap/tot:>10.3f} {x.std():>8.3f}")

# coupling demo: two oscillators, one drives the other
print("\ncoupled pair (osc0 supercritical 10Hz -> osc1 subcritical): coherence should rise")
C = np.array([[0, 0.0], [0.5, 0]])
z = simulate([2.0, -2.0], [10.0, 10.0], C=C, sigma=0.1, T=20.0, fs=fs)
x0, x1 = z[:, 0].real, z[:, 1].real
print(f"  osc1 alpha rel-power with coupling: {band_power(x1,fs,8,13)/(band_power(x1,fs,1,45)+1e-12):.3f}")
print("PASS if alpha power rises sharply as mu crosses 0 (bifurcation).")
