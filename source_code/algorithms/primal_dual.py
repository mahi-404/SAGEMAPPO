"""Primal-dual treatment of the safety-critical constraints (paper Sec. XI-B, Eqs. (33)-(35)).

Constraint order everywhere: ``url`` (C1), ``trk`` (C2), ``sem`` (C3), ``risk`` (C4).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Tuple

import numpy as np

CONSTRAINT_KEYS: Tuple[str, ...] = ("url", "trk", "sem", "risk")
URL_MODES: Tuple[str, ...] = ("raw", "normalized")


def _check_keys(name: str, values: Mapping[str, float]) -> Dict[str, float]:
    if set(values) != set(CONSTRAINT_KEYS):
        raise ValueError(f"{name} must define exactly the keys {CONSTRAINT_KEYS}")
    return {k: float(values[k]) for k in CONSTRAINT_KEYS}


class DualVariables:
    """Non-negative multipliers lambda = [url, trk, sem, risk] (Eq. (33)).

    Args:
        eta_lambda: dual learning rate.
        tolerance: epsilon_k^tol of Eq. (35), per constraint.
        init: initial multipliers (>= 0), per constraint.
    """

    def __init__(
        self,
        eta_lambda: float,
        tolerance: Mapping[str, float],
        init: Mapping[str, float],
    ) -> None:
        if eta_lambda <= 0:
            raise ValueError("eta_lambda must be > 0")
        self.eta_lambda = float(eta_lambda)
        self.tolerance = _check_keys("tolerance", tolerance)
        self._init = _check_keys("init", init)
        if any(v < 0 for v in self._init.values()):
            raise ValueError("initial multipliers must be >= 0")
        if any(v < 0 for v in self.tolerance.values()):
            raise ValueError("tolerances must be >= 0")
        self.values: Dict[str, float] = dict(self._init)

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "DualVariables":
        pd = cfg["primal_dual"]
        return cls(float(pd["eta_lambda"]), pd["tolerance"], pd["lambda_init"])

    def reset(self) -> None:
        self.values = dict(self._init)

    def update(self, g_hat: Mapping[str, float]) -> Dict[str, float]:
        """Eq. (35): lambda_k <- [lambda_k + eta (G_hat_k - eps_k^tol)]^+.

        ``g_hat`` is the batch-average violation (see :func:`batch_average`).
        """
        new: Dict[str, float] = {}
        for k in CONSTRAINT_KEYS:
            g = float(g_hat[k])
            if not np.isfinite(g):
                raise FloatingPointError(f"non-finite batch violation for '{k}': {g}")
            new[k] = max(0.0, self.values[k] + self.eta_lambda * (g - self.tolerance[k]))
        self.values = new
        return dict(new)

    def save(self, path: str | Path) -> None:
        """Write ``dual_variables.json`` (spec Sec. 24); enough to restore the object."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"values": self.values, "eta_lambda": self.eta_lambda,
                   "tolerance": self.tolerance, "init": self._init}
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "DualVariables":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        duals = cls(payload["eta_lambda"], payload["tolerance"], payload["init"])
        values = _check_keys("values", payload["values"])
        if any(v < 0 for v in values.values()):
            raise ValueError("stored multipliers must be >= 0")
        duals.values = values
        return duals


def url_mode_from_config(cfg: Dict[str, Any]) -> str:
    """The configured G_url definition (``primal_dual.url_violation``)."""
    mode = str(cfg["primal_dual"]["url_violation"])
    if mode not in URL_MODES:
        raise ValueError(f"primal_dual.url_violation must be one of {URL_MODES}")
    return mode


def constraint_costs(info: Dict[str, Any], url_mode: str = "raw") -> Dict[str, float]:
    """Aggregate costs G_t^{url, trk, sem, risk} (Eqs. (29)-(32)) from an env ``info``.

    ``url_mode='raw'`` is Eq. (25)/(29) literally. ``'normalized'`` uses
    mean_i min(g_url / h_max, cap), a rescaling that is NOT in the paper.
    """
    if url_mode not in URL_MODES:
        raise ValueError(f"url_mode must be one of {URL_MODES}")
    costs = {k: float(info["G"][k]) for k in CONSTRAINT_KEYS}
    if url_mode == "normalized":
        costs["url"] = float(np.mean(info["violations"]["url_norm"]))
    return costs


def batch_average(costs: Iterable[Mapping[str, float]]) -> Dict[str, float]:
    """Batch-average violation G_hat_k over the latest rollout (Eq. (35))."""
    rows = list(costs)
    if not rows:
        raise ValueError("cannot average an empty batch of constraint costs")
    return {k: float(np.mean([row[k] for row in rows])) for k in CONSTRAINT_KEYS}


def sage_reward(
    r_lyapunov: float, duals: DualVariables, costs: Mapping[str, float]
) -> Tuple[float, Dict[str, float]]:
    """Eq. (34): r_SAGE = r_L - sum_k lambda_k G_k.

    Returns the reward and the per-constraint penalties lambda_k * G_k.
    """
    penalties = {k: duals.values[k] * float(costs[k]) for k in CONSTRAINT_KEYS}
    return float(r_lyapunov - sum(penalties.values())), penalties
