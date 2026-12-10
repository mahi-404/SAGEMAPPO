"""Collect saved ``eval.json`` files across seeds and aggregate (mean, std, 95% t-CI)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from evaluation.metrics import aggregate_runs


def collect(root, algorithm: str, experiment: str, protocol: str, mode: str, fname: str = "eval.json") -> Dict[int, Dict[str, float]]:
    """{seed: metrics} for every seed directory that has an eval.json."""
    base = Path(root) / algorithm / experiment
    out: Dict[int, Dict[str, float]] = {}
    if not base.exists():
        return out
    for d in sorted(base.iterdir(), key=lambda p: p.name):
        f = d / fname
        if d.is_dir() and d.name.isdigit() and f.exists():
            e = json.loads(f.read_text())
            if protocol in e and mode in e[protocol]:
                out[int(d.name)] = e[protocol][mode]
    return out


def summarize(root, algorithm: str, experiment: str, protocol: str, mode: str, fname: str = "eval.json"):
    runs = collect(root, algorithm, experiment, protocol, mode, fname)
    if not runs:
        raise FileNotFoundError(f"no eval.json for {algorithm}/{experiment} ({protocol}, {mode})")
    return {"seeds": sorted(runs), "stats": aggregate_runs([runs[s] for s in sorted(runs)])}


def md_table(rows: Dict[str, Dict], cols) -> str:
    """rows: label -> summarize() output."""
    out = ["| method | n | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 2)]
    for lab, r in rows.items():
        cells = []
        for c in cols:
            s = r["stats"][c]
            cells.append(f"{s['mean']:.3g}" + ("" if s["n"] == 1 else f" ± {s['ci_half']:.2g}"))
        out.append(f"| {lab} | {len(r['seeds'])} | " + " | ".join(cells) + " |")
    return "\n".join(out)
