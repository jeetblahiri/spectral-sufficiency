"""B3 — brain state as a first-class latent (axis 01).

* :mod:`eegfm.state.spectral` — differentiable slow (vigilance) features used to *anchor*
  ``z_state`` to physiology during training.
* :mod:`eegfm.state.segment` — slow-feature stream + change-point/cluster segmentation
  ("segment by quasi-stationarity") with validation against Sleep-EDF hypnograms.

``z_state`` itself lives in the encoder (FiLM-conditions the content path) so the same
modules behave differently across wake/sleep — state is signal, conditioned on, not a
nuisance to scrub.
"""
