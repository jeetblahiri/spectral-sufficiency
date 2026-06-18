"""Quick diagnostics for B3: re-ref drift + subject-id leakage for z_content-only,
combined [z_content||z_state], and band-power — on identical windows. Lets us check the
B2 invariance wins survive state-conditioning without waiting for the full probe eval.

  PYTHONPATH=. python -u scripts/diag_b3.py <ckpt> <manifest>
"""
import json
import sys

from eegfm import config, manifest
from eegfm.eval import diagnostics
from eegfm.eval.baselines import BandPowerExtractor
from eegfm.eval.fm_extractor import FMExtractor
from scripts.eval_b1 import diag_windows

ckpt, mani = sys.argv[1], sys.argv[2]
recs = manifest.read_jsonl(mani)
dw = diag_windows(recs, n_recs=20, per_rec=8)
subs = [w["subject_id"] for w in dw]


def report(name, ex):
    d = {"drift": diagnostics.rereference_drift(ex, dw),
         "subj": diagnostics.subject_id_decodability(ex.extract_batch(dw), subs)}
    print(name, json.dumps(d))


for mode in ("content", "content_state"):
    report(f"FM[{mode}]", FMExtractor(ckpt, repr_mode=mode))
report("bandpower", BandPowerExtractor(fs=config.TARGET_FS))
