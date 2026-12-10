"""Generate the Phase 12 graphs from saved results (never re-runs experiments)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from evaluation.metrics import aggregate
from evaluation.statistical_summary import summarize
from visualization.plots import STYLE, grouped_bars, line_with_ci

# (graph file, metric, axis label) - metrics at the default N (bars); vs-N versions are made in Phase 14
BAR_METRICS = [
    ("g01_mission_utility", "mission_utility", "Mission utility"),
    ("g02_energy", "energy_j", "Energy per slot per AMM (J)"),
    ("g03_aoi", "aoi_s", "Average AoI (s)"),
    ("g05_viol_urllc", "viol_urllc", "URLLC violation rate"),
    ("g06_viol_tracking", "viol_tracking", "Tracking violation rate"),
    ("g07_viol_semantic", "viol_semantic", "Semantic violation rate"),
    ("g08_viol_risk", "viol_risk", "Generative-risk violation rate"),
    ("g09_mec_util", "mec_utilization", "MEC utilization"),
    ("g10_bw_util", "bandwidth_utilization", "Bandwidth utilization"),
    ("g11_ap_util", "ap_utilization", "AP utilization"),
]
# method key -> (algorithm dir, experiment suffix, mode)
METHODS = {
    "sage_mappo": ("sage_mappo", "", "deterministic"),
    "sage_mappo_reset": ("sage_mappo", "_reset_queues", "deterministic"),
    "independent_ppo": ("independent_ppo", "", "deterministic"),
    "lyapunov_greedy": ("lyapunov_greedy", "", "n/a"),
    "heuristic": ("heuristic", "", "n/a"),
    "random": ("random", "", "n/a"),
}


def method_summary(root, key: str, experiment: str, protocol: str, mode: str | None = None):
    alg, suffix, m = METHODS[key]
    return summarize(root, alg, experiment + suffix, protocol, mode or m)


def collect_all(root, experiment: str, protocol: str, mode: str | None = None) -> Dict[str, Dict]:
    out = {}
    for k in METHODS:
        try:
            m = None if mode is None or METHODS[k][2] == "n/a" else mode
            out[k] = method_summary(root, k, experiment, protocol, m)
        except FileNotFoundError:
            pass
    return out


def bar_graphs(root, experiment, protocol, out, mode=None) -> List[str]:
    res = collect_all(root, experiment, protocol, mode)
    tag = f"{protocol}" + (f"_{mode}" if mode else "")
    return [grouped_bars({k: r["stats"][metric] for k, r in res.items()}, label,
                         f"{label} - default N, {protocol}-queue protocol", Path(out) / f"{name}_{tag}.png")
            for name, metric, label in BAR_METRICS]


def read_logs(root, alg: str, experiment: str) -> Dict[int, Dict[str, np.ndarray]]:
    import csv
    logs = {}
    for d in sorted((Path(root) / alg / experiment).glob("[0-9]*")):
        f = d / "train_log.csv"
        if f.exists():
            rows = list(csv.DictReader(open(f)))
            logs[int(d.name)] = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    return logs


def convergence_graphs(root, experiment, protocol, out, mode="deterministic") -> List[str]:
    """Graphs 4 and 12: training curves (mean +- 95% CI over training seeds) with baselines as references."""
    spec = {"sage_mappo": ("sage_mappo", experiment), "sage_mappo_reset": ("sage_mappo", experiment + "_reset_queues"),
            "independent_ppo": ("independent_ppo", experiment)}
    paths = []
    ev = collect_all(root, experiment, protocol, mode)
    for fname, col, ylab, metric in [("g12_conv_utility", "utility", "Training utility per slot", "mission_utility"),
                                    ("g12_conv_energy", "energy", "Training energy (J)", "energy_j"),
                                    ("g12_conv_aoi", "aoi", "Training AoI (s)", "aoi_s"),
                                    ("g12_conv_viol_urllc", "G_url", "Training G_url (URLLC aggregate)", None)]:
        series, x = {}, None
        for k, (alg, exp) in spec.items():
            logs = read_logs(root, alg, exp)
            if not logs:
                continue
            n = min(len(v[col]) for v in logs.values())
            arr = np.array([v[col][:n] for v in logs.values()])
            x = next(iter(logs.values()))["env_steps"][:n]
            ci = [aggregate(arr[:, i])["ci_half"] for i in range(n)]
            series[k] = {"mean": arr.mean(0), "ci": ci}
        if not series:
            continue
        hl = {k: ev[k]["stats"][metric]["mean"] for k in ("lyapunov_greedy", "heuristic", "random")
              if metric and k in ev}
        paths.append(line_with_ci(x, series, "Environment steps", ylab, ylab + " (training; dashed = evaluation of non-learning baselines)"
                                  if hl else ylab, Path(out) / f"{fname}.png", hlines=hl))
    # graph 4: average reward vs training episode (each method's OWN training reward; not comparable across methods)
    series, x = {}, None
    for k, (alg, exp) in spec.items():
        col = "reward" if alg == "independent_ppo" else "r_lyapunov"
        logs = read_logs(root, alg, exp)
        if logs:
            n = min(len(v[col]) for v in logs.values()); arr = np.array([v[col][:n] for v in logs.values()])
            x = next(iter(logs.values()))["env_steps"][:n] / float(1)
            series[k] = {"mean": arr.mean(0), "ci": [aggregate(arr[:, i])["ci_half"] for i in range(n)]}
    for k in list(series):
        if k == "independent_ppo":                                   # different reward definition: separate figure
            paths.append(line_with_ci(x, {k: series[k]}, "Environment steps", "Mean individual reward U_i - w E_i",
                                      "Graph 4: Independent PPO training reward (own definition)", Path(out) / "g04_reward_ippo.png"))
            del series[k]
    if series:
        paths.append(line_with_ci(x, series, "Environment steps", "Mean r_L per slot (Eq. 23)",
                                  "Graph 4: SAGE-MAPPO training reward r_L vs training progress", Path(out) / "g04_reward_sage.png"))
    return paths


def v_graphs(root, out, protocol="carry", mode="deterministic", vs=(10, 50, 100, 500, 1000)) -> List[str]:
    paths = []
    for fname, metrics in [("g13_utility_vs_V", [("mission_utility", "Mission utility")]),
                           ("g13_energy_vs_V", [("energy_j", "Energy (J)")]),
                           ("g13_aoi_vs_V", [("aoi_s", "AoI (s)")]),
                           ("g14_viol_urllc_vs_V", [("viol_urllc", "URLLC violation rate")]),
                           ("g14_viol_tracking_vs_V", [("viol_tracking", "Tracking violation rate")]),
                           ("g14_viol_semantic_vs_V", [("viol_semantic", "Semantic violation rate")]),
                           ("g14_viol_risk_vs_V", [("viol_risk", "Risk violation rate")])]:
        metric, label = metrics[0]
        series = {}
        for k in ("sage_mappo", "sage_mappo_reset", "lyapunov_greedy"):
            means, cis = [], []
            for V in vs:
                try:
                    r = method_summary(root, k, f"V{V:g}", protocol, mode if METHODS[k][2] != "n/a" else None)
                    means.append(r["stats"][metric]["mean"]); cis.append(r["stats"][metric]["ci_half"])
                except FileNotFoundError:
                    means.append(np.nan); cis.append(np.nan)
            if np.isfinite(means).any():
                series[k] = {"mean": means, "ci": cis}
        if series:
            paths.append(line_with_ci(list(vs), series, "Lyapunov parameter V (log scale)", label,
                                      f"{label} vs V ({protocol}-queue protocol)", Path(out) / f"{fname}.png", logx=True))
    return paths


def main() -> None:  # pragma: no cover - thin CLI
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    ap.add_argument("--experiment", default="main")
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args()
    paths = []
    for proto in ("carry", "reset"):
        paths += bar_graphs(a.root, a.experiment, proto, a.out, "deterministic")
        paths += bar_graphs(a.root, a.experiment, proto, a.out, "sampled")
    paths += convergence_graphs(a.root, a.experiment, "carry", a.out)
    for proto in ("carry", "reset"):
        paths += v_graphs(a.root, a.out, proto)
    print(len(paths), "figures written to", a.out)


if __name__ == "__main__":  # pragma: no cover
    main()
