"""Per-AMM energy model (paper Sec. IV-B, Eq. (9))."""

from __future__ import annotations

from typing import Dict

import numpy as np


def compute_energy(
    *,
    local_flops: np.ndarray,
    offload: np.ndarray,
    f_loc: np.ndarray,
    r: np.ndarray,
    p_comm: np.ndarray,
    p_sens: np.ndarray,
    uplink_time_s: np.ndarray,
    eta_loc: float,
    kappa_chip: float,
    p_idle_w: float,
    slot_s: float,
    sensing_energy_always: bool = False,
) -> Dict[str, np.ndarray]:
    """Eq. (9): energy per AMM per slot (J).

    E = r dT [ C_{1:s}/eta * kappa * f_loc^2
               + I{s<L} ( p_comm * D_tx/R_ul + p_sens / r ) ] + P_idle dT

    ``uplink_time_s`` is D_tx/R_ul from the canonical latency computation
    (``latency.compute_latency``) so the equation is not duplicated.

    Flagged interpretation: literal Eq. (9) charges sensing energy only when
    s < L; ``sensing_energy_always=True`` charges it for every split.
    """
    frames = r * slot_s
    local = frames * local_flops / eta_loc * kappa_chip * f_loc**2
    comm = frames * np.where(offload, p_comm * uplink_time_s, 0.0)
    sens_mask = np.ones_like(offload, dtype=bool) if sensing_energy_always else offload
    sens = frames * np.where(sens_mask, p_sens / r, 0.0)
    idle = np.full_like(local, p_idle_w * slot_s)
    return {
        "local": local,
        "comm": comm,
        "sens": sens,
        "idle": idle,
        "total": local + comm + sens + idle,
    }
