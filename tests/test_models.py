"""Unit tests for the B2 encoder (CPU, tiny). The headline claim — montage invariance —
is tested directly: z_content must be invariant to channel permutation."""
import torch

from eegfm.models import ContentStyleModel, vicreg_loss


def _model():
    torch.manual_seed(0)
    return ContentStyleModel(d=32, n_src=4, d_content=32, d_style=16,
                             n_montage=3, n_subject=10).eval()


def test_content_is_permutation_invariant():
    m = _model()
    B, C, T = 2, 8, 400
    x = torch.randn(B, C, T); pos = torch.randn(B, C, 3); mask = torch.ones(B, C, dtype=torch.bool)
    with torch.no_grad():
        z1 = m.encode_content(x, pos, mask)
        perm = torch.randperm(C)
        z2 = m.encode_content(x[:, perm], pos[:, perm], mask[:, perm])
    assert torch.allclose(z1, z2, atol=1e-4), (z1 - z2).abs().max().item()


def test_handles_variable_channel_count():
    m = _model()
    for C in (2, 5, 19):
        x = torch.randn(1, C, 400); pos = torch.randn(1, C, 3); mask = torch.ones(1, C, dtype=torch.bool)
        z = m.encode_content(x, pos, mask)
        assert z.shape == (1, 32)


def test_forward_shapes():
    m = _model()
    B, C, T = 3, 6, 400
    out = m(torch.randn(B, C, T), torch.randn(B, C, 3), torch.ones(B, C, dtype=torch.bool))
    assert out["z_content"].shape == (B, 32)
    assert out["z_style"].shape == (B, 16)
    assert out["z_state"].shape == (B, 16)
    assert out["state_recon"].shape == (B, 6)        # n_slow
    assert out["style_logits"].shape == (B, 3)
    assert out["subject_logits"].shape == (B, 10)


def test_encode_repr_and_state_invariance():
    m = _model()
    B, C, T = 2, 8, 400
    x = torch.randn(B, C, T); pos = torch.randn(B, C, 3); mask = torch.ones(B, C, dtype=torch.bool)
    with torch.no_grad():
        zc, zs = m.encode_repr(x, pos, mask)
        assert zc.shape == (B, 32) and zs.shape == (B, 16)
        perm = torch.randperm(C)
        _, zs2 = m.encode_repr(x[:, perm], pos[:, perm], mask[:, perm])
    assert torch.allclose(zs, zs2, atol=1e-4)        # z_state is montage-invariant too


def test_masking_changes_content():
    m = _model()
    x = torch.randn(1, 6, 400); pos = torch.randn(1, 6, 3)
    full = torch.ones(1, 6, dtype=torch.bool)
    part = full.clone(); part[0, 3:] = False
    with torch.no_grad():
        assert not torch.allclose(m.encode_content(x, pos, full), m.encode_content(x, pos, part))


def test_vicreg_runs():
    z1, z2 = torch.randn(16, 32), torch.randn(16, 32)
    loss, parts = vicreg_loss(z1, z2)
    assert loss.ndim == 0 and {"inv", "var", "cov"} <= set(parts)


# --- B4 oscillation+coupling model ---
def _osc():
    from eegfm.models import OscContentStyleModel
    torch.manual_seed(0)
    return OscContentStyleModel(d=32, n_src=4, d_content=32, d_style=16, d_state=16,
                                n_bands=6, n_montage=3, n_subject=10).eval()


def test_osc_forward_and_coupling_shapes():
    m = _osc()
    B, C, T = 3, 8, 800
    out = m(torch.randn(B, C, T), torch.randn(B, C, 3), torch.ones(B, C, dtype=torch.bool))
    assert out["z_content"].shape == (B, 32)
    assert out["z_state"].shape == (B, 16)
    assert out["state_recon"].shape == (B, 6)


def test_osc_content_permutation_invariant():
    m = _osc()
    B, C, T = 2, 8, 800
    x = torch.randn(B, C, T); pos = torch.randn(B, C, 3); mask = torch.ones(B, C, dtype=torch.bool)
    with torch.no_grad():
        z1 = m.encode_content(x, pos, mask)
        perm = torch.randperm(C)
        z2 = m.encode_content(x[:, perm], pos[:, perm], mask[:, perm])
    assert torch.allclose(z1, z2, atol=1e-3), (z1 - z2).abs().max().item()


def test_osc_variable_channels():
    m = _osc()
    for C in (2, 5, 19):
        z = m.encode_content(torch.randn(1, C, 800), torch.randn(1, C, 3),
                             torch.ones(1, C, dtype=torch.bool))
        assert z.shape == (1, 32)
