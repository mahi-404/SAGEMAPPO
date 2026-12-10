"""Lyapunov virtual queues and drift-plus-penalty reward (paper Sec. XI-A, Eqs. (19)-(23)).

Algorithm 2 ordering: the reward of slot t uses the queues Q(t); the queues are
updated to Q(t+1) afterwards (lines 23-24).
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np


def _check_finite(**arrays: np.ndarray) -> None:
    for name, arr in arrays.items():
        if not np.all(np.isfinite(arr)):
            raise FloatingPointError(f"non-finite values in '{name}': {arr}")


def update_energy_queue(
    q_energy: np.ndarray, energy_j: np.ndarray, energy_budget_j: float
) -> np.ndarray:
    """Eq. (19): Q^E(t+1) = [Q^E(t) + E_{i,t} - P_bar_budget * dT]^+."""
    _check_finite(q_energy=q_energy, energy_j=energy_j)
    return np.maximum(0.0, q_energy + energy_j - energy_budget_j)


def update_aoi_queue(
    q_aoi: np.ndarray, aoi_s: np.ndarray, aoi_max_s: float
) -> np.ndarray:
    """Eq. (20): Q^Delta(t+1) = [Q^Delta(t) + Delta_{i,t} - Delta_bar_max]^+.

    ``aoi_s`` is Delta_{i,t} of the slot being processed (before the Eq. (15)
    update), exactly as written in the paper.
    """
    _check_finite(q_aoi=q_aoi, aoi_s=aoi_s)
    return np.maximum(0.0, q_aoi + aoi_s - aoi_max_s)


def lyapunov_function(q_energy: np.ndarray, q_aoi: np.ndarray) -> float:
    """Eq. (21): L(Q) = 0.5 * sum_i [(Q^E_i)^2 + (Q^Delta_i)^2]."""
    return float(0.5 * (np.sum(np.square(q_energy)) + np.sum(np.square(q_aoi))))


def lyapunov_reward(
    *,
    V: float,
    utility: np.ndarray,
    energy_j: np.ndarray,
    q_energy: np.ndarray,
    q_aoi: np.ndarray,
    aoi_s: np.ndarray,
    omega_E: float,
    energy_budget_j: float,
    aoi_max_s: float,
) -> Tuple[float, Dict[str, Any]]:
    """Eq. (23): drift-plus-penalty reward before the safety penalties.

    r_L =  V * sum_i (U_i - omega_E E_i)
         - sum_i Q^E_i     (E_i     - P_bar_budget dT)
         - sum_i Q^Delta_i (Delta_i - Delta_bar_max)

    ``q_energy`` / ``q_aoi`` are Q(t), i.e. BEFORE this slot's update. The returned
    components are SIGNED contributions to the reward and sum to ``reward``.
    """
    if V <= 0:
        raise ValueError("Lyapunov parameter V must be > 0")
    _check_finite(utility=utility, energy_j=energy_j, aoi_s=aoi_s,
                  q_energy=q_energy, q_aoi=q_aoi)
    utility_term = V * (utility - omega_E * energy_j)
    energy_term = -q_energy * (energy_j - energy_budget_j)
    aoi_term = -q_aoi * (aoi_s - aoi_max_s)
    per_amm = utility_term + energy_term + aoi_term
    reward = float(np.sum(per_amm))
    return reward, {
        "reward": reward,
        "utility_term": float(np.sum(utility_term)),
        "energy_queue_term": float(np.sum(energy_term)),
        "aoi_queue_term": float(np.sum(aoi_term)),
        "per_amm": per_amm,
    }


def reward_kwargs(cfg: Dict[str, Any]) -> Dict[str, float]:
    """Scalar arguments of :func:`lyapunov_reward` taken from the config.

    omega_E, the per-slot energy budget (P_bar * dT) and the AoI limit come from
    ``env.mission`` so that each quantity has a single source.
    """
    mission = cfg["env"]["mission"]
    return {
        "V": float(cfg["lyapunov"]["V"]),
        "omega_E": float(mission["energy_weight"]),
        "energy_budget_j": float(mission["p_budget_w"]) * float(mission["slot_duration_s"]),
        "aoi_max_s": float(mission["aoi_max_s"]),
    }


class VirtualQueues:
    """Per-AMM energy and AoI virtual queues with Q(0) = 0 (Algorithm 2, line 3)."""

    def __init__(self, n_amm: int, energy_budget_j: float, aoi_max_s: float) -> None:
        if n_amm < 1:
            raise ValueError("n_amm must be >= 1")
        if energy_budget_j <= 0 or aoi_max_s <= 0:
            raise ValueError("energy budget and AoI limit must be > 0")
        self.n_amm = n_amm
        self.energy_budget_j = float(energy_budget_j)
        self.aoi_max_s = float(aoi_max_s)
        self.reset()

    @classmethod
    def from_env(cls, env: Any) -> "VirtualQueues":
        """Build queues with the budget/limit of the environment's mission config."""
        m = env.p.mission
        return cls(env.p.n_amm, m.p_budget_w * m.slot_duration_s, m.aoi_max_s)

    def reset(self) -> None:
        self.q_energy = np.zeros(self.n_amm)
        self.q_aoi = np.zeros(self.n_amm)

    @property
    def value(self) -> float:
        """Current Lyapunov function L(Q), Eq. (21)."""
        return lyapunov_function(self.q_energy, self.q_aoi)

    def update(self, energy_j: np.ndarray, aoi_s: np.ndarray) -> Dict[str, float]:
        """Advance Q(t) -> Q(t+1) via Eqs. (19)-(20); return the realised drift."""
        before = self.value
        self.q_energy = update_energy_queue(self.q_energy, energy_j, self.energy_budget_j)
        self.q_aoi = update_aoi_queue(self.q_aoi, aoi_s, self.aoi_max_s)
        after = self.value
        return {"lyapunov": after, "drift": after - before}
