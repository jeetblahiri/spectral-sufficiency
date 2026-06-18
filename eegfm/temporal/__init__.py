"""Temporal latent dynamics (B5 step 1 / axis 01 transition grammar + axis 03 forecasting).

A bidirectional Transformer over sequences of frozen per-window embeddings, pretrained by
masked-latent prediction (predict a masked epoch's latent from its context). This adds the
temporal axis the per-window encoder lacks — the state-conditional *dynamics* the thesis
says EEG-ness lives in — and is the cheap (frozen-latent) on-ramp to full B5 pretraining.
"""
from .model import TemporalTransformer  # noqa: F401
