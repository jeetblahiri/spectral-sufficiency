"""CortOscSSM — amortized inference of oscillator parameters from a window.

Encoder: project the window to source space via the (montage/reference-aware) lead-field
pseudo-inverse, take per-source spectra, and predict each source's (μ, ω, σ). A global
learnable coupling C completes the generative model. Training matches the model CSD to the
empirical CSD; the frozen representation [μ, ω, logσ, source-logpower] lives in source space
-> structurally montage/reference-invariant.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from . import leadfield as LF
from .spectral import empirical_csd, model_csd


class CortOscSSM(nn.Module):
    def __init__(self, K: int = 19, f_lo: float = 1.0, f_hi: float = 45.0, n_freq: int = 45,
                 fs: float = 200.0, use_coupling: bool = True):
        super().__init__()
        self.K, self.fs = K, fs
        self.register_buffer("freqs", torch.linspace(f_lo, f_hi, n_freq))
        self.register_buffer("src_pos", torch.from_numpy(LF.source_positions().astype(np.float32)))
        self.f_lo, self.f_hi = f_lo, f_hi
        # per-source encoder over the source log-PSD -> (mu_raw, omega_raw, logsig)
        self.src_net = nn.Sequential(nn.Linear(n_freq, 64), nn.GELU(), nn.Linear(64, 64),
                                     nn.GELU(), nn.Linear(64, 3))
        self.logC = nn.Parameter(torch.full((K, K), -3.0)) if use_coupling else None

    def _lead_field(self, pos, ref_op=None):
        """pos[B,C,3] -> L[B,C,K]; optional per-batch reference operator R[B,C,C] (L_eff=R·L)."""
        L = torch.exp(-((pos[:, :, None, :] - self.src_pos[None, None, :, :]) ** 2).sum(-1)
                      / (2 * LF.KERNEL_ELL ** 2))                      # [B,C,K]
        if ref_op is not None:
            L = ref_op @ L
        return L

    def _coupling(self, B):
        if self.logC is None:
            return None
        C = torch.nn.functional.softplus(self.logC) * (1 - torch.eye(self.K, device=self.logC.device))
        return C.unsqueeze(0).expand(B, -1, -1)

    def params(self, y, pos, ref_op=None):
        """Infer (mu, omega, sigma2, source_logpow, L) from a window y[B,C,T]."""
        L = self._lead_field(pos, ref_op)
        Lpinv = torch.linalg.pinv(L, rcond=1e-3)                      # [B,K,C]
        s_hat = Lpinv @ y                                             # [B,K,T] source signals
        s_csd = empirical_csd(s_hat, self.fs, self.freqs)             # [B,F,K,K]
        s_psd = torch.diagonal(s_csd.real, dim1=-2, dim2=-1).clamp(min=1e-8)  # [B,F,K]
        feat = torch.log(s_psd).transpose(1, 2)                       # [B,K,F]
        raw = self.src_net(feat)                                      # [B,K,3]
        mu = -torch.nn.functional.softplus(raw[..., 0])               # μ<0 (stable, damped)
        omega = self.f_lo + (self.f_hi - self.f_lo) * torch.sigmoid(raw[..., 1])
        sigma2 = torch.nn.functional.softplus(raw[..., 2]) + 1e-3
        src_logpow = torch.log(s_psd.mean(1) + 1e-8)                  # [B,K]
        return mu, omega, sigma2, src_logpow, L

    def forward(self, y, pos, ref_op=None):
        mu, omega, sigma2, _, L = self.params(y, pos, ref_op)
        S_model = model_csd(mu, omega, self._coupling(y.shape[0]), sigma2, L, self.freqs)
        S_emp = empirical_csd(y, self.fs, self.freqs)
        return S_model, S_emp

    @torch.no_grad()
    def encode(self, y, pos, ref_op=None):
        """Frozen representation: [μ, ω, logσ, source-logpower] (source space -> montage-invariant)."""
        mu, omega, sigma2, src_logpow, _ = self.params(y, pos, ref_op)
        return torch.cat([mu, omega, torch.log(sigma2), src_logpow], dim=-1)  # [B, 4K]


# canonical band centers (Hz): delta, theta, alpha, sigma, beta, gamma
BAND_CENTERS = [2.0, 6.0, 10.0, 14.0, 23.0, 37.0]


def band_centers(n_bands: int):
    """6 physiological bands, else evenly-spaced centers (model-capacity scaling axis)."""
    import torch as _t
    if n_bands <= len(BAND_CENTERS):
        return _t.tensor(BAND_CENTERS[:n_bands])
    return _t.linspace(2.0, 42.0, n_bands)


class BankCOSM(nn.Module):
    """COSM v2/v3 — an oscillator BANK per source (K_src sources x n_bands bands).

    Each source carries one Stuart-Landau oscillator per band (multi-rhythm spectrum).
    With ``use_coupling`` the same-band oscillators couple ACROSS sources (band-block
    diffusive coupling) so the model produces genuine inter-region coherence, not just
    volume conduction — and the representation gains source-space coherence (connectivity).
    Everything stays in source space -> structurally montage-invariant.
    """

    def __init__(self, K_src: int = 19, n_bands: int = 6, f_lo: float = 1.0, f_hi: float = 45.0,
                 n_freq: int = 40, fs: float = 200.0, use_coupling: bool = False, **kw):
        super().__init__()
        self.K_src, self.n_bands, self.fs = K_src, n_bands, fs
        self.f_lo, self.f_hi = f_lo, f_hi
        self.use_coupling = use_coupling
        self.register_buffer("freqs", torch.linspace(f_lo, f_hi, n_freq))
        self.register_buffer("src_pos", torch.from_numpy(LF.source_positions().astype(np.float32)))
        self.register_buffer("band_centers", band_centers(n_bands))
        self.src_net = nn.Sequential(nn.Linear(n_freq, 96), nn.GELU(), nn.Linear(96, 96),
                                     nn.GELU(), nn.Linear(96, n_bands * 3))
        if use_coupling:
            self.logC = nn.Parameter(torch.full((n_bands, K_src, K_src), -3.0))

    def _lead_src(self, pos, ref_op=None):
        L = torch.exp(-((pos[:, :, None, :] - self.src_pos[None, None, :, :]) ** 2).sum(-1)
                      / (2 * LF.KERNEL_ELL ** 2))                      # [B,C,K_src]
        return ref_op @ L if ref_op is not None else L

    def _coupling(self):
        C = torch.nn.functional.softplus(self.logC)                    # [nb,Ks,Ks]
        C = 0.5 * (C + C.transpose(-1, -2))                            # symmetric
        return C * (1 - torch.eye(self.K_src, device=C.device))        # zero diagonal

    def params(self, y, pos, ref_op=None):
        """Return mu, omega, sigma2, band_logpow, src_coh (each [B,Ks,nb]) + L_src[B,C,Ks]."""
        B = y.shape[0]
        L_src = self._lead_src(pos, ref_op)
        s_hat = torch.linalg.pinv(L_src, rcond=1e-3) @ y               # [B,Ks,T] source signals
        from .spectral import empirical_csd
        s_csd = empirical_csd(s_hat, self.fs, self.freqs)              # [B,F,Ks,Ks]
        s_psd = torch.diagonal(s_csd.real, dim1=-2, dim2=-1).clamp(min=1e-8)  # [B,F,Ks]
        feat = torch.log(s_psd).transpose(1, 2)                        # [B,Ks,F]
        raw = self.src_net(feat).view(B, self.K_src, self.n_bands, 3)
        mu = -torch.nn.functional.softplus(raw[..., 0])
        omega = self.band_centers.view(1, 1, -1) + 2.0 * torch.tanh(raw[..., 1])
        sigma2 = torch.nn.functional.softplus(raw[..., 2]) + 1e-3
        # per-band source coherence (connectivity) + power, averaged within each band
        d = s_psd.clamp(min=1e-8)
        coh = s_csd.abs() / (torch.sqrt(d[..., :, None] * d[..., None, :]) + 1e-8)  # [B,F,Ks,Ks]
        bp, bc = [], []
        for fc in self.band_centers.tolist():
            m = (self.freqs >= fc - 2) & (self.freqs <= fc + 2)
            bp.append(s_psd[:, m].mean(1))                             # [B,Ks]
            cb = coh[:, m].mean(1)                                     # [B,Ks,Ks]
            off = cb * (1 - torch.eye(self.K_src, device=cb.device))
            bc.append(off.sum(-1) / (self.K_src - 1))                  # [B,Ks] mean coherence to others
        band_logpow = torch.log(torch.stack(bp, -1) + 1e-8)           # [B,Ks,nb]
        src_coh = torch.stack(bc, -1)                                  # [B,Ks,nb]
        return mu, omega, sigma2, band_logpow, src_coh, L_src

    def _model_csd(self, mu, omega, sigma2, L_src):
        """Band-block coupled (or diagonal) source dynamics -> scalp CSD. mu,...[B,Ks,nb]."""
        B, Ks, nb = mu.shape
        F = self.freqs.shape[0]
        diagc = (mu + 1j * 2 * math.pi * omega).permute(0, 2, 1)       # [B,nb,Ks]
        eye = torch.eye(Ks, device=mu.device, dtype=torch.cfloat)
        if self.use_coupling:
            C = self._coupling().to(torch.cfloat)                      # [nb,Ks,Ks]
            Cb = C.unsqueeze(0).expand(B, -1, -1, -1)
            A = Cb + torch.diag_embed(diagc - Cb.sum(-1))              # diffusive: diag -= rowsum
        else:
            A = torch.diag_embed(diagc)                                # [B,nb,Ks,Ks]
        iwf = (1j * 2 * math.pi * self.freqs).to(torch.cfloat)         # [F]
        Mf = iwf.view(1, 1, F, 1, 1) * eye.view(1, 1, 1, Ks, Ks) - A.view(B, nb, 1, Ks, Ks)
        H = torch.linalg.inv(Mf)                                       # [B,nb,F,Ks,Ks]
        sig2b = sigma2.permute(0, 2, 1).to(torch.cfloat)               # [B,nb,Ks]
        Hs = H * sig2b.view(B, nb, 1, 1, Ks)
        S_src = (Hs @ H.conj().transpose(-1, -2)).sum(1)               # [B,F,Ks,Ks] (sum over bands)
        Lc = L_src.to(torch.cfloat).view(B, 1, L_src.shape[1], Ks)
        return Lc @ S_src @ Lc.conj().transpose(-1, -2)                # [B,F,C,C]

    def forward(self, y, pos, ref_op=None):
        from .spectral import empirical_csd
        mu, omega, sigma2, _, _, L_src = self.params(y, pos, ref_op)
        return self._model_csd(mu, omega, sigma2, L_src), empirical_csd(y, self.fs, self.freqs)

    @torch.no_grad()
    def encode(self, y, pos, ref_op=None):
        mu, omega, sigma2, band_logpow, src_coh, _ = self.params(y, pos, ref_op)
        flat = lambda t: t.reshape(t.shape[0], -1)
        return torch.cat([flat(mu), flat(omega), flat(torch.log(sigma2)),
                          flat(band_logpow), flat(src_coh)], dim=-1)   # [B, 5*Ks*nb]


class StateCOSM(nn.Module):
    """State-bottleneck oscillator model (axis-01 thesis: vigilance = bifurcation control).

    A low-dim per-window state s is the ONLY per-window variable; it modulates the band
    criticalities μ and log-amplitudes (the Stuart-Landau bifurcation parameters), while the
    band centers and base params are shared constants. Trained self-supervised to reproduce
    the per-channel spectrum. If s then linearly decodes sleep stage, vigilance is empirically
    a low-dimensional bifurcation-control coordinate.
    """

    def __init__(self, n_ch: int = 2, n_bands: int = 6, d_state: int = 3, n_freq: int = 40,
                 f_lo: float = 1.0, f_hi: float = 45.0, fs: float = 200.0, **kw):
        super().__init__()
        self.n_ch, self.n_bands, self.d_state, self.fs = n_ch, n_bands, d_state, fs
        self.register_buffer("freqs", torch.linspace(f_lo, f_hi, n_freq))
        self.register_buffer("band_centers", band_centers(n_bands))
        self.enc = nn.Sequential(nn.Linear(n_ch * n_freq, 64), nn.GELU(),
                                 nn.Linear(64, 64), nn.GELU(), nn.Linear(64, d_state))
        self.mu_base = nn.Parameter(torch.zeros(n_ch, n_bands))
        self.logsig_base = nn.Parameter(torch.zeros(n_ch, n_bands))
        self.Wmu = nn.Parameter(torch.randn(d_state, n_ch, n_bands) * 0.1)
        self.Wsig = nn.Parameter(torch.randn(d_state, n_ch, n_bands) * 0.1)
        self.w_off = nn.Parameter(torch.zeros(n_ch, n_bands))

    def _emp_psd(self, y):
        from .spectral import empirical_csd
        S = empirical_csd(y, self.fs, self.freqs)
        return torch.diagonal(S.real, dim1=-2, dim2=-1).clamp(min=1e-8).transpose(1, 2)  # [B,C,F]

    def infer(self, y):
        psd = self._emp_psd(y)
        s = self.enc(torch.log(psd).reshape(y.shape[0], -1))                  # [B,d_state]
        mu = -torch.nn.functional.softplus(self.mu_base.unsqueeze(0) + torch.einsum("bd,dcn->bcn", s, self.Wmu))
        logsig = self.logsig_base.unsqueeze(0) + torch.einsum("bd,dcn->bcn", s, self.Wsig)
        omega = self.band_centers.view(1, 1, -1) + 2.0 * torch.tanh(self.w_off).unsqueeze(0)
        sigma2 = torch.nn.functional.softplus(logsig) + 1e-3
        return s, mu, omega, sigma2, psd

    def _model_psd(self, mu, omega, sigma2):
        B, C, nb = mu.shape
        Fq = self.freqs.shape[0]
        denom = (1j * 2 * math.pi * self.freqs).view(1, 1, Fq, 1) - (mu + 1j * 2 * math.pi * omega).view(B, C, 1, nb)
        H2 = sigma2.view(B, C, 1, nb) / (denom.abs() ** 2 + 1e-8)             # [B,C,F,nb]
        return H2.sum(-1)                                                     # [B,C,F]

    def forward(self, y):
        s, mu, omega, sigma2, psd = self.infer(y)
        return self._model_psd(mu, omega, sigma2), psd

    @torch.no_grad()
    def encode(self, y, mode="full"):
        s, mu, omega, sigma2, psd = self.infer(y)
        if mode == "state":
            return s
        bp = []
        for fc in self.band_centers.tolist():
            m = (self.freqs >= fc - 2) & (self.freqs <= fc + 2)
            bp.append(torch.log(psd[:, :, m].mean(-1) + 1e-8))                # [B,C]
        flat = lambda t: t.reshape(t.shape[0], -1)
        # omega is a shared constant (not state-driven) -> no per-window info, excluded.
        return torch.cat([s, flat(mu), flat(torch.log(sigma2)), flat(torch.stack(bp, -1))], -1)


class UniCOSM(nn.Module):
    """Unified COSM: source-space oscillator BANK (montage-invariant, power-only — we learned
    connectivity features break invariance) PLUS a per-window global STATE that modulates the
    band criticalities (vigilance = bifurcation control). One architecture; ``identity_lead``
    treats channels as sources for low-channel montages (e.g. 2-ch sleep), else it projects
    through the lead-field to K_src canonical sources.

    Representation = [s, μ, logσ, band-power] — montage-invariant + interpretable state.
    """

    def __init__(self, K_src: int = 19, n_bands: int = 6, d_state: int = 6, n_freq: int = 40,
                 f_lo: float = 1.0, f_hi: float = 45.0, fs: float = 200.0,
                 identity_lead: bool = False, state_readout: bool = True, **kw):
        super().__init__()
        self.K_src, self.n_bands, self.d_state, self.fs = K_src, n_bands, d_state, fs
        self.identity_lead = identity_lead
        # state_readout: the generative model uses state-modulated μ (so s is trained on vigilance),
        # but the REPRESENTATION reports the unmodulated per-source μ (keeps v2 focal detail) + s.
        self.state_readout = state_readout
        self.register_buffer("freqs", torch.linspace(f_lo, f_hi, n_freq))
        self.register_buffer("src_pos", torch.from_numpy(LF.source_positions().astype(np.float32)))
        self.register_buffer("band_centers", band_centers(n_bands))
        self.src_net = nn.Sequential(nn.Linear(n_freq, 96), nn.GELU(), nn.Linear(96, 96),
                                     nn.GELU(), nn.Linear(96, n_bands * 3))
        self.state_net = nn.Sequential(nn.Linear(n_freq, 64), nn.GELU(), nn.Linear(64, d_state))
        self.Wmu = nn.Parameter(torch.randn(d_state, n_bands) * 0.1)   # state -> band criticality shift
        # state head reconstructs the pooled spectrum (low-dim vigilance bottleneck) — trained
        # by aux loss, NOT by modulating the bank, so per-source μ stays pure (keeps focal detail).
        self.state_decode = nn.Linear(d_state, n_freq)

    def _sources(self, y, pos, ref_op):
        if self.identity_lead:
            return y, None                                            # channels ARE sources
        L = torch.exp(-((pos[:, :, None, :] - self.src_pos[None, None, :, :]) ** 2).sum(-1)
                      / (2 * LF.KERNEL_ELL ** 2))                      # [B,C,K_src]
        if ref_op is not None:
            L = ref_op @ L
        return torch.linalg.pinv(L, rcond=1e-3) @ y, L                # [B,K_src,T], L

    def params(self, y, pos=None, ref_op=None):
        from .spectral import empirical_csd
        s_hat, L = self._sources(y, pos, ref_op)
        K = s_hat.shape[1]
        psd = torch.diagonal(empirical_csd(s_hat, self.fs, self.freqs).real,
                             dim1=-2, dim2=-1).clamp(min=1e-8)         # [B,F,K]
        feat = torch.log(psd).transpose(1, 2)                         # [B,K,F]
        raw = self.src_net(feat).view(y.shape[0], K, self.n_bands, 3)
        pooled = torch.log(psd).mean(-1)                              # [B,F] pooled source spectrum
        s = self.state_net(pooled)                                    # [B,d_state]
        mu_local = -torch.nn.functional.softplus(raw[..., 0])          # per-source criticality (pure bank)
        if self.state_readout:
            mu_used = mu_local                                        # generative bank is PURE (state via aux loss only)
        else:
            mu_used = -torch.nn.functional.softplus(raw[..., 0] + (s @ self.Wmu).unsqueeze(1))
        omega = self.band_centers.view(1, 1, -1) + 2.0 * torch.tanh(raw[..., 1])
        sigma2 = torch.nn.functional.softplus(raw[..., 2]) + 1e-3
        bp = []
        for fc in self.band_centers.tolist():
            m = (self.freqs >= fc - 2) & (self.freqs <= fc + 2)
            bp.append(torch.log(psd[:, m].mean(1) + 1e-8))            # [B,K]
        band_logpow = torch.stack(bp, -1)                            # [B,K,n_bands]
        return s, mu_local, mu_used, omega, sigma2, band_logpow, pooled, s_hat, L

    def _model_csd(self, mu, omega, sigma2, s_hat, L):
        B, K, nb = mu.shape
        Fq = self.freqs.shape[0]
        denom = (1j * 2 * math.pi * self.freqs).view(1, 1, Fq, 1) - (mu + 1j * 2 * math.pi * omega).view(B, K, 1, nb)
        src_psd = (sigma2.view(B, K, 1, nb) / (denom.abs() ** 2 + 1e-8)).sum(-1)   # [B,K,F] source PSD
        if self.identity_lead:                                       # channels=sources -> diagonal scalp CSD
            S = torch.zeros(B, Fq, K, K, dtype=torch.cfloat, device=mu.device)
            idx = torch.arange(K, device=mu.device)
            S[:, :, idx, idx] = src_psd.transpose(1, 2).to(torch.cfloat)
            return S
        Lc = L.to(torch.cfloat).view(B, 1, L.shape[1], K)
        Ssrc = torch.diag_embed(src_psd.transpose(1, 2).to(torch.cfloat))          # [B,F,K,K]
        return Lc @ Ssrc @ Lc.conj().transpose(-1, -2)

    def forward(self, y, pos=None, ref_op=None):
        from .spectral import empirical_csd
        s, mu_local, mu_used, omega, sigma2, _, _, s_hat, L = self.params(y, pos, ref_op)
        return self._model_csd(mu_used, omega, sigma2, s_hat, L), empirical_csd(y, self.fs, self.freqs)

    def aux_loss(self, y, pos=None, ref_op=None):
        """State bottleneck: reconstruct the pooled spectrum from s (trains s without touching μ)."""
        s, _, _, _, _, _, pooled, _, _ = self.params(y, pos, ref_op)
        return torch.nn.functional.mse_loss(self.state_decode(s), pooled)

    @torch.no_grad()
    def encode(self, y, pos=None, ref_op=None, mode="full"):
        s, mu_local, mu_used, omega, sigma2, band_logpow, _, _, _ = self.params(y, pos, ref_op)
        if mode == "state":
            return s
        # parallel readout: per-source PURE-bank μ + ω (peak freq / slowing) + σ + power, plus state s
        flat = lambda t: t.reshape(t.shape[0], -1)
        return torch.cat([s, flat(mu_local), flat(omega), flat(torch.log(sigma2)),
                          flat(band_logpow)], dim=-1)


def make_model(model_kw: dict):
    kw = dict(model_kw)
    kind = kw.pop("kind", "single")
    if kind == "uni":
        return UniCOSM(**kw)
    if kind == "bank":
        return BankCOSM(**kw)
    return CortOscSSM(**kw)
