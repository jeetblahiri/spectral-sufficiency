"""B1 — frozen-probe evaluation harness (axis 06).

Build the falsifiable target *before* the model: a common feature-extractor contract,
baseline extractors (band-power floor, untrained conv), runnable probe tasks
(sleep-staging, abnormal detection, developmental age), a fixed linear-probe recipe with
subject-disjoint splits + few-shot curves, and invariance/identity diagnostics.

Any model (a baseline now, the EEG-FM later) plugs in by implementing
:class:`eegfm.eval.features.FeatureExtractor`.
"""
