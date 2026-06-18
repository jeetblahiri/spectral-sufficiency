"""B2 — montage-invariant content/style encoder (lead-field-motivated front end).

The architecture realizes the axis-02/04 priors at prototype scale:
  * channels enter keyed by 3D geometry, never by index;
  * a position-aware *set* encoder pools an arbitrary, masked channel set into K virtual
    sources -> ``z_content`` (montage-invariant by construction);
  * a separate pool yields ``z_style`` trained to carry the recording nuisance
    (montage/reference) so it leaves the content path;
  * a gradient-reversed subject head scrubs identity from ``z_content``.

Trained with invariance (re-reference/montage views) + VICReg anti-collapse, so frozen
``z_content`` can be measured against the B1 floors and diagnostics.
"""
from .encoder import ContentStyleModel, GeometrySetEncoder, TemporalConvEncoder  # noqa: F401
from .losses import vicreg_loss  # noqa: F401
from .osc_encoder import OscContentStyleModel  # noqa: F401


def build_model(arch: str, **kw):
    """arch: 'conv' (B2/B3 temporal-conv) | 'osc' (B4 oscillation+coupling)."""
    return OscContentStyleModel(**kw) if arch == "osc" else ContentStyleModel(**kw)
