"""Phase 11 metrics: per-run metric extraction and statistics across seeds.

All metrics are computed from the per-slot records of :func:`baselines.runner.run_policy`, so every
method is measured identically (same reward Eq. (23), same constraint definitions).
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Sequence

import numpy as np

# metric name -> slot key (means over all slots and episodes)
SLOT_METRICS: Dict[str, str] = {
    "mission_utility": "utility",
    "reward_lyapunov": "r_lyapunov",          # Eq. (23), common to all methods
    "reward_diagnostic": "reward_diagnostic",  # U - omega*E
    "energy_j": "energy",
    "aoi_s": "aoi",
    "latency_s": "latency",
    "iou": "iou",
    "risk": "risk",
    "delivery_success": "delivery",
    "viol_urllc": "viol_url",
    "viol_tracking": "viol_trk",
    "viol_semantic": "viol_sem",
    "viol_risk": "viol_risk",
    "constraint_satisfaction": "sat_all",     # fraction of slots with all four aggregates within tolerance
    "mec_utilization": "util_mec",
    "bandwidth_utilization": "util_bw",
    "ap_utilization": "util_ap",
    "offload_fraction": "offload_frac",
    "viol_resource": "viol_resource",          # slots whose executed action breaks a coupled capacity/association constraint
    "mec_unstable": "mec_unstable",
}
# higher is better (True) / lower is better (False); used by tables
HIGHER_BETTER = {"mission_utility": True, "reward_lyapunov": True, "reward_diagnostic": True,
                 "delivery_success": True, "iou": True, "constraint_satisfaction": True}


def queue_stability(slots: Sequence[Dict[str, float]], episodes: int, tol: float) -> Dict[str, float]:
    """Virtual-queue stability: growth rate of Q^E + Q^Delta (mean over AMMs) per slot.

    Per episode the rate is (final - initial)/T; a bounded queue has rate ~ 0 over long runs. Returns the mean
    rate, the final and the maximum queue level and ``queue_stable`` (1 if mean rate <= ``tol``).
    """
    ep = np.array([s["episode"] for s in slots])
    q = np.array([s["q_energy"] + s["q_aoi"] for s in slots])
    rates = []
    for e in range(int(episodes)):
        qe = q[ep == e]
        if len(qe) > 1:
            rates.append((qe[-1] - qe[0]) / (len(qe) - 1))
    rate = float(np.mean(rates)) if rates else 0.0
    return {"queue_growth_rate": rate, "queue_final": float(q[-1]), "queue_max": float(q.max()),
            "queue_stable": float(rate <= tol)}


def run_metrics(slots: Sequence[Dict[str, float]], cfg: Dict[str, Any]) -> Dict[str, float]:
    """One scalar per metric for one (method, seed) run."""
    if not slots:
        raise ValueError("no slots")
    out = {m: float(np.mean([s[k] for s in slots])) for m, k in SLOT_METRICS.items()}
    n_ep = int(max(s["episode"] for s in slots)) + 1
    out.update(queue_stability(slots, n_ep, float(cfg["evaluation"]["queue_rate_tol"])))
    return out


# two-sided 97.5% t quantiles are taken from scipy
def aggregate(values: Iterable[float], confidence: float = 0.95) -> Dict[str, float]:
    """mean, sample std (ddof=1) and the t-distribution CI half-width across seeds.

    With n = 1 the std and CI are undefined and returned as NaN (never 0).
    """
    from scipy import stats

    v = np.asarray(list(values), dtype=float)
    n = len(v)
    if n == 0:
        raise ValueError("no values")
    mean = float(v.mean())
    if n == 1:
        return {"mean": mean, "std": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"),
                "ci_half": float("nan"), "n": 1}
    std = float(v.std(ddof=1))
    half = float(stats.t.ppf(0.5 + confidence / 2.0, n - 1) * std / np.sqrt(n))
    return {"mean": mean, "std": std, "ci_low": mean - half, "ci_high": mean + half, "ci_half": half, "n": n}


def aggregate_runs(per_seed: Sequence[Dict[str, float]], confidence: float = 0.95) -> Dict[str, Dict[str, float]]:
    """Aggregate a list of ``run_metrics`` dicts (one per seed) metric by metric."""
    keys = per_seed[0].keys()
    return {k: aggregate([r[k] for r in per_seed], confidence) for k in keys}
