"""Constraint violations C1-C12 of the SAGE-Split problem (paper Secs. VII-VIII, XI).

Every violation is returned separately. Per-AMM violations have shape ``(N,)``,
per-object violations ``(N, K)`` (zero for non-critical objects), per-AP
violations ``(M,)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np

from environment import channel


@dataclass(frozen=True)
class Limits:
    """Constraint thresholds and capacities (all from the config)."""

    n_amm: int
    n_ap: int
    n_layers: int
    p_max_w: float
    b_ul_max_hz: float
    b_dl_max_hz: float
    f_total_flops: float
    f_urllc_flops: float
    urllc_mask: np.ndarray
    max_aps: int
    fronthaul_bits: float
    fronthaul_per_second: bool
    c_min: float
    r_min: float
    r_max: float
    f_loc_min_hz: float
    f_loc_max_hz: float
    tau_max_s: float
    delta_th: float
    risk_max: float
    p_budget_w: float
    aoi_max_s: float
    slot_s: float
    queue_margin: float
    url_norm_cap: float


def urllc_threshold_gain(
    *,
    offload: np.ndarray,
    t_other_s: np.ndarray,
    tx_bits: np.ndarray,
    b_comm: np.ndarray,
    p_comm: np.ndarray,
    tau_max_s: float,
    n0: float,
    interference_w: float,
    eps: float,
    cap: float,
) -> np.ndarray:
    """Threshold aggregate gain h_th below which T > tau_max (Sec. VII).

    ``t_other_s`` is the latency EXCLUDING uplink transmission (nominal downlink).
    * offload and time budget > 0: invert Eq. (1) at R_th = D_tx / (tau_max - t_other)
    * offload and no time budget left: outage is certain -> ``cap``
    * fully local: no channel dependence -> 0 if the local latency meets tau_max,
      otherwise ``cap`` (deadline missed deterministically).
    Result is capped at ``cap`` (numerical proxy for guaranteed outage).
    """
    budget = tau_max_s - t_other_s
    has_budget = offload & (budget > eps)
    required = np.where(has_budget, tx_bits / np.maximum(budget, eps), 0.0)
    g = channel.threshold_gain(required, b_comm, p_comm, n0, interference_w, eps)
    h_off = np.where(has_budget, g, cap)
    h_loc = np.where(t_other_s > tau_max_s, cap, 0.0)
    return np.minimum(np.where(offload, h_off, h_loc), cap)


def _excess(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.maximum(lo - x, 0.0) + np.maximum(x - hi, 0.0)


def compute_constraint_violations(
    lim: Limits,
    act: Dict[str, np.ndarray],
    *,
    offload: np.ndarray,
    tx_bits: np.ndarray,
    b_dl_hz: np.ndarray,
    latency_s: np.ndarray,
    rho_queue: np.ndarray,
    h_th: np.ndarray,
    h_max: np.ndarray,
    iou: np.ndarray,
    phi: np.ndarray,
    phi_min: np.ndarray,
    risk: np.ndarray,
    critical: np.ndarray,
    energy_j: np.ndarray,
    aoi_s: np.ndarray,
    aoi_next_s: np.ndarray,
) -> Dict[str, Any]:
    """Compute every constraint violation for the executed action ``act``.

    ``act`` holds the RAW action (no clipping): keys ``split, ap, c, r, f_loc,
    f_mec, f_mec_gen, rho_gen, b_comm, b_sens, p_comm, p_sens``.
    """
    a = np.asarray(act["ap"], dtype=float)
    crit = critical.astype(float)
    n_crit = max(float(crit.sum()), 1.0)

    # --- C1 URLLC: g_url = [h_th - h_max]^+  (Eq. (25)) ---------------------
    g_url = np.maximum(h_th - h_max, 0.0)
    g_url_norm = np.minimum(g_url / np.maximum(h_max, 1e-300), lim.url_norm_cap)

    # --- C2 / C3 / C4 per critical object (Eqs. (26)-(28)) -----------------
    g_trk = np.maximum(lim.delta_th - iou, 0.0) * crit
    g_sem = np.maximum(phi_min - phi, 0.0) * crit
    g_risk = np.maximum(risk - lim.risk_max, 0.0) * crit

    # --- C5 feasibility: T <= 1/r -----------------------------------------
    feasibility = np.maximum(latency_s - 1.0 / np.maximum(act["r"], 1e-12), 0.0)

    # --- C6 MEC capacity ---------------------------------------------------
    f_sum = float(np.sum(act["f_mec"] + act["f_mec_gen"]))
    mec_capacity = max(f_sum - lim.f_total_flops, 0.0)
    mec_urllc = max(float(np.sum(act["f_mec"][lim.urllc_mask])) - lim.f_urllc_flops, 0.0)

    # --- C7 radio ----------------------------------------------------------
    radio_power = np.maximum(act["p_comm"] + act["p_sens"] - lim.p_max_w, 0.0)
    b_ul_total = float(np.sum(act["b_comm"] + act["b_sens"]))
    radio_bw_ul = max(b_ul_total - lim.b_ul_max_hz, 0.0)
    radio_bw_dl = max(float(np.sum(b_dl_hz)) - lim.b_dl_max_hz, 0.0)

    # --- C8 association + fronthaul (Eq. (2)) -----------------------------
    a_bin = (a > 0.5).astype(float)
    n_sel = a_bin.sum(axis=1)
    association = np.maximum(n_sel - lim.max_aps, 0.0)
    no_ap_offload = (offload & (n_sel < 1)).astype(float)
    per_ap_term = tx_bits * (act["r"] if lim.fronthaul_per_second else 1.0)
    fronthaul_load = np.sum(a_bin * per_ap_term[:, None], axis=0)
    fronthaul = np.maximum(fronthaul_load - lim.fronthaul_bits, 0.0)

    # --- C9 / C10 long-term deficits (per-slot increments, Eqs. (19)-(20)) --
    battery_deficit = np.maximum(energy_j - lim.p_budget_w * lim.slot_s, 0.0)
    freshness_deficit = np.maximum(aoi_s - lim.aoi_max_s, 0.0)
    freshness_deficit_next = np.maximum(aoi_next_s - lim.aoi_max_s, 0.0)

    # --- C11 queue stability: rho < 1 whenever s < L -----------------------
    queue_stability = np.where(
        offload, np.maximum(rho_queue - (1.0 - lim.queue_margin), 0.0), 0.0
    )

    # --- C12 domain validity (scale-free) ---------------------------------
    f_range = lim.f_loc_max_hz - lim.f_loc_min_hz
    domain = (
        _excess(act["c"], lim.c_min, 1.0) / (1.0 - lim.c_min)
        + _excess(act["r"], lim.r_min, lim.r_max) / (lim.r_max - lim.r_min)
        + _excess(act["f_loc"], lim.f_loc_min_hz, lim.f_loc_max_hz) / f_range
        + _excess(act["rho_gen"], 0.0, 1.0)
        + np.maximum(-act["f_mec"], 0.0) / lim.f_total_flops
        + np.maximum(-act["f_mec_gen"], 0.0) / lim.f_total_flops
        + np.maximum(-act["b_comm"], 0.0) / lim.b_ul_max_hz
        + np.maximum(-act["b_sens"], 0.0) / lim.b_ul_max_hz
        + np.maximum(-act["p_comm"], 0.0) / lim.p_max_w
        + np.maximum(-act["p_sens"], 0.0) / lim.p_max_w
        + np.sum(np.minimum(np.abs(a), np.abs(a - 1.0)), axis=1)
    )

    # --- Aggregates, Eqs. (29)-(32) ---------------------------------------
    aggregates = {
        "url": float(np.mean(g_url)),
        "trk": float(g_trk.sum() / n_crit),
        "sem": float(g_sem.sum() / n_crit),
        "risk": float(g_risk.sum() / n_crit),
    }

    tol = 1e-12
    physical_ok = bool(
        np.all(domain <= tol)
        and np.all(radio_power <= tol)
        and radio_bw_ul <= tol
        and radio_bw_dl <= tol
        and mec_capacity <= tol
        and mec_urllc <= tol
        and np.all(association <= tol)
        and np.all(no_ap_offload <= tol)
        and np.all(fronthaul <= tol)
        and np.all(queue_stability <= tol)
        and np.all(feasibility <= tol)
    )

    return {
        "url": g_url,
        "url_norm": g_url_norm,
        "trk": g_trk,
        "sem": g_sem,
        "risk": g_risk,
        "feasibility": feasibility,
        "mec_capacity": mec_capacity,
        "mec_urllc": mec_urllc,
        "radio_power": radio_power,
        "radio_bw_ul": radio_bw_ul,
        "radio_bw_dl": radio_bw_dl,
        "association": association,
        "no_ap_offload": no_ap_offload,
        "fronthaul": fronthaul,
        "fronthaul_load": fronthaul_load,
        "battery_deficit": battery_deficit,
        "freshness_deficit": freshness_deficit,
        "freshness_deficit_next": freshness_deficit_next,
        "queue_stability": queue_stability,
        "domain": domain,
        "aggregates": aggregates,
        "physical_ok": physical_ok,
    }
