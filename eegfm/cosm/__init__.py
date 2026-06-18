"""COSM — Cortical Oscillator State-Space Model (the physics-native alternative).

EEG is the scalp shadow of a low-dimensional nonlinear dynamical system observed through
a known linear operator. So model it as one: K coupled Stuart-Landau (Hopf) oscillators

    ż_k = (μ_k + i·ω_k)·z_k − |z_k|²·z_k + Σ_j C_kj·(z_j − z_k) + σ_k·ξ(t)
    y    = L · Re(z)                 # lead-field observation (montage-specific)

* μ_k  = distance to a Hopf bifurcation (μ<0 damped/noise-driven resonance; μ>0 limit cycle)
* ω_k  = natural frequency;  C = coupling (connectivity);  L = lead-field
Trained by matching the model's analytic cross-spectral density (linearized near the fixed
point) to the empirical CSD — amortized neural-mass spectral fitting. The latent lives in
source space, so montage/reference invariance is STRUCTURAL, not trained (the failure mode
of the transformer FM in Test B).
"""
