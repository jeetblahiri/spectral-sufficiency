"""Orchestrate: extract frozen features for a probe task, run the probe + diagnostics.

Features are extracted per recording (each EDF opened once) for efficiency. The same
flow serves the band-power floor today and the EEG-FM later — only the extractor changes.
"""
from __future__ import annotations

import time
from typing import Any, Optional

import numpy as np

from . import linear_probe, protocol
from .probes import ProbeItem, ProbeTask
from ..windows import load_windows_for_record


def extract_features(task: ProbeTask, extractor, allow_bipolar=True, log=print):
    """Return (X[N,D], items[N]) aligned, extracting per recording."""
    by_rec: dict[str, tuple[dict, list[ProbeItem]]] = {}
    for it in task.items:
        by_rec.setdefault(it.group, (it.rec, []))[1].append(it)

    X, items = [], []
    t0 = time.time()
    for n, (rid, (rec, its)) in enumerate(by_rec.items()):
        t_starts = [it.t_start for it in its]
        wins = list(load_windows_for_record(rec, t_starts, task.window_sec, task.target_fs, allow_bipolar))
        if not wins:
            continue
        its = its[:len(wins)]
        X.append(extractor.extract_batch(wins))
        items.extend(its)
        if (n + 1) % 25 == 0:
            log(f"    [{task.name}] {n+1}/{len(by_rec)} recs, {len(items)} windows "
                f"({time.time()-t0:.0f}s)")
    if not X:
        raise RuntimeError(f"no features extracted for task {task.name}")
    return np.concatenate(X, axis=0), items


def run_task(task: ProbeTask, extractor, few_shot=True, log=print) -> dict[str, Any]:
    X, items = extract_features(task, extractor, log=log)
    # let numpy infer dtype: str labels -> unicode (sklearn ok), int labels -> int.
    # forcing object dtype makes sklearn reject integer class labels as "unknown".
    if task.kind == "classification":
        y = np.array([it.y for it in items])
    else:
        y = np.array([it.y for it in items], dtype=float)
    split = np.array([it.split for it in items])
    groups = np.array([it.group for it in items])
    domain = np.array([it.domain for it in items])

    tr, te = split == "train", split == "test"
    if te.sum() == 0 or tr.sum() == 0:
        return {"kind": task.kind, "error": f"empty split (train={tr.sum()}, test={te.sum()})"}

    g_te = list(groups[te]) if (task.kind == "classification" and task.record_level) else None
    metrics = linear_probe.evaluate(X[tr], y[tr], X[te], y[te], task.kind, task.classes, g_te)
    out: dict[str, Any] = {"kind": task.kind, "metrics": metrics,
                           "bar": protocol.check_bar(task.name, metrics),
                           "feat_dim": int(X.shape[1])}
    if few_shot and task.kind == "classification":
        out["few_shot"] = linear_probe.few_shot_curve(X[tr], y[tr], X[te], y[te],
                                                       task.kind, task.classes)
    if task.name == "age" and task.kind == "regression":
        out["cross_site"] = _cross_site(X, y, domain, task)
    return out


def _cross_site(X, y, domain, task) -> Optional[dict]:
    """Train on TUH, test on SiteA (and reverse) — cross-site transfer (axis 06 Test B)."""
    sites = [s for s in ("TUH", "SiteA") if (domain == s).sum() > 20]
    if len(sites) < 2:
        return {"note": "need >=2 sites with data"}
    res = {}
    for tr_site in sites:
        te_site = [s for s in sites if s != tr_site][0]
        m = linear_probe.evaluate(X[domain == tr_site], y[domain == tr_site],
                                  X[domain == te_site], y[domain == te_site], task.kind, None)
        res[f"{tr_site}->{te_site}"] = {"mae": round(m["mae"], 2), "r2": round(m["r2"], 3)}
    return res


def run_suite(tasks: list[ProbeTask], extractor, diag_windows=None, log=print) -> dict[str, Any]:
    result = {"extractor": extractor.name, "tasks": {}}
    for task in tasks:
        log(f">> task: {task.name} ({len(task.items)} items)")
        result["tasks"][task.name] = run_task(task, extractor, log=log)
    if diag_windows is not None:
        from . import diagnostics
        result["diagnostics"] = {
            "rereference_drift": diagnostics.rereference_drift(extractor, diag_windows),
            "subject_id_decodability": diagnostics.subject_id_decodability(
                extractor.extract_batch(diag_windows), [w["subject_id"] for w in diag_windows]),
        }
    return result
