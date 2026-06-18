"""Coverage report over a manifest (axis 05 §6).

Diversity > hours. Before scaling data we want every (state-proxy × health × montage)
cell occupied, and we want to see subject/site/montage spread. This prints a compact
report and flags empty target cells so they become explicit blind spots, not silent
gaps.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    total_hours = sum(r.get("duration_s", 0.0) for r in records) / 3600.0
    subjects = {r["subject_id"] for r in records}
    sites = {r.get("site") for r in records}
    montages = {r.get("montage_id") for r in records}

    def grp(keyfn):
        d = defaultdict(lambda: {"n": 0, "hours": 0.0, "subjects": set()})
        for r in records:
            k = keyfn(r)
            d[k]["n"] += 1
            d[k]["hours"] += r.get("duration_s", 0.0) / 3600.0
            d[k]["subjects"].add(r["subject_id"])
        return {k: {"n": v["n"], "hours": round(v["hours"], 1),
                    "subjects": len(v["subjects"])} for k, v in d.items()}

    bad = [r["rec_id"] for r in records if r.get("quality_flags")]
    return {
        "n_records": len(records),
        "n_subjects": len(subjects),
        "n_sites": len(sites),
        "n_montages": len(montages),
        "total_hours": round(total_hours, 1),
        "by_dataset": grp(lambda r: r.get("dataset")),
        "by_health": grp(lambda r: r.get("health")),
        "by_paradigm": grp(lambda r: r.get("paradigm")),
        "by_montage": grp(lambda r: r.get("montage_id")),
        "by_age_band": grp(lambda r: r.get("age_band") or "unknown"),
        "n_flagged": len(bad),
    }


def format_report(summary: dict[str, Any]) -> str:
    lines = ["=" * 64, "EEG-FM coverage report", "=" * 64,
             f"records={summary['n_records']}  subjects={summary['n_subjects']}  "
             f"sites={summary['n_sites']}  montages={summary['n_montages']}  "
             f"hours={summary['total_hours']}  flagged={summary['n_flagged']}"]
    for key in ("by_dataset", "by_health", "by_paradigm", "by_montage", "by_age_band"):
        lines.append(f"\n[{key}]")
        for k, v in sorted(summary[key].items(), key=lambda kv: -kv[1]["hours"]):
            lines.append(f"  {str(k):24s} n={v['n']:>6d}  hours={v['hours']:>8.1f}  subjects={v['subjects']:>5d}")
    return "\n".join(lines)
