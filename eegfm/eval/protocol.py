"""Pre-registered pass bars + report assembly (axis 06 §1, §7).

Bars are fixed up front so we can't move goalposts. Probes needing labels we don't yet
have (PDR, spindle, asymmetry) are listed as ``not_evaluable`` rather than silently
dropped. The band-power baseline is expected to be a *strong* floor — its job is to set
the number the EEG-FM must clear.
"""
from __future__ import annotations

import json
from typing import Any

PASS_BARS = {
    "sleep":    {"metric": "kappa", "bar": 0.70, "dir": ">="},
    "abnormal": {"metric": "record_auroc", "bar": 0.85, "dir": ">="},
    "age":      {"metric": "mae", "bar": 12.0, "dir": "<="},   # provisional (years)
}

NOT_EVALUABLE = {
    "pdr": "needs eyes-open/closed or PDR annotations",
    "spindle": "needs sleep micro-event annotations",
    "asymmetry": "needs lateralized-pathology labels",
}


def check_bar(task: str, metrics: dict[str, Any]):
    spec = PASS_BARS.get(task)
    if not spec or spec["metric"] not in metrics:
        return None
    v = metrics[spec["metric"]]
    if v is None or (isinstance(v, float) and v != v):
        return None
    ok = v >= spec["bar"] if spec["dir"] == ">=" else v <= spec["bar"]
    return {"metric": spec["metric"], "value": round(float(v), 4),
            "bar": spec["bar"], "dir": spec["dir"], "pass": bool(ok)}


def format_report(result: dict[str, Any]) -> str:
    L = ["=" * 70, f"EEG-FM B1 frozen-probe report — extractor: {result.get('extractor')}", "=" * 70]
    for task, r in result.get("tasks", {}).items():
        L.append(f"\n[{task}]  kind={r.get('kind')}  n_train={r.get('metrics',{}).get('n_train')}  "
                 f"n_test={r.get('metrics',{}).get('n_test')}")
        for k, v in r.get("metrics", {}).items():
            if k in ("n_train", "n_test"):
                continue
            L.append(f"    {k:16s} {v if not isinstance(v, float) else round(v, 4)}")
        bar = r.get("bar")
        if bar:
            L.append(f"    -> bar {bar['metric']} {bar['dir']} {bar['bar']}: "
                     f"{'PASS' if bar['pass'] else 'BELOW'} ({bar['value']})")
        if r.get("few_shot"):
            fs = "  ".join(f"k={k}:{m['balanced_acc_mean']:.3f}" for k, m in r["few_shot"].items())
            L.append(f"    few-shot bal-acc: {fs}")
        if r.get("cross_site"):
            L.append(f"    cross-site {r['cross_site']}")
    if result.get("diagnostics"):
        L.append("\n[diagnostics]")
        for k, v in result["diagnostics"].items():
            L.append(f"    {k}: {json.dumps(v)}")
    L.append("\n[not evaluable yet] " + ", ".join(f"{k} ({v})" for k, v in NOT_EVALUABLE.items()))
    return "\n".join(L)
