"""Stuart-Landau oscillator-network SDE integrator (the generative physics).

Used for the H1 sanity check — a rhythm must EMERGE as μ crosses the Hopf bifurcation
(μ<0: low-amplitude noise-driven resonance; μ>0: sustained limit cycle). No transformer
can be asked to do this; it's the whole point of a physics-native model.
"""
from __future__ import annotations

import numpy as np


def simulate(mu, omega_hz, C=None, sigma=0.1, T=10.0, fs=200.0, seed=0):
    """Euler-Maruyama integrate K coupled SL oscillators. Returns z[T_steps, K] complex.

    mu[K], omega_hz[K] (Hz), C[K,K] coupling (optional), sigma noise std.
    """
    rng = np.random.default_rng(seed)
    mu = np.asarray(mu, float); w = 2 * np.pi * np.asarray(omega_hz, float)
    K = len(mu)
    if C is None:
        C = np.zeros((K, K))
    C = np.asarray(C, float)
    Crow = C.sum(1)
    dt = 1.0 / fs
    n = int(T * fs)
    z = (0.01 * (rng.standard_normal(K) + 1j * rng.standard_normal(K)))
    out = np.zeros((n, K), complex)
    sdt = np.sqrt(dt)
    for t in range(n):
        coupling = C @ z - Crow * z
        dz = ((mu + 1j * w) * z - (np.abs(z) ** 2) * z + coupling) * dt
        noise = sigma * sdt * (rng.standard_normal(K) + 1j * rng.standard_normal(K))
        z = z + dz + noise
        out[t] = z
    return out


def band_power(sig, fs, f_lo, f_hi):
    """Power of a real signal in [f_lo,f_hi]."""
    from scipy.signal import welch
    f, p = welch(sig, fs=fs, nperseg=min(len(sig), int(fs * 2)))
    m = (f >= f_lo) & (f < f_hi)
    return float(np.trapezoid(p[m], f[m]))
