"""Goal-oriented semantic utility (paper Secs. V, Eqs. (10)-(14)).

Shapes: per-AMM quantities ``s, c, rho_gen, r, T, sigma_v, aoi`` are ``(N,)``;
per-object quantities (``phi_base``, ``zeta``, ``width``...) are ``(N, K)``.
"""

from __future__ import annotations

import numpy as np


def fidelity_split(
    s: np.ndarray,
    c: np.ndarray,
    phi_base: np.ndarray,
    beta1: float,
    beta2: float,
    xi_table: np.ndarray,
) -> np.ndarray:
    """Eq. (10): Phi_split = Phi_base [1 - exp(-beta1 c^beta2 xi(s))].

    ``xi_table`` holds xi(0..L); the paper fixes only xi(0) = xi(L) = 1.
    """
    xi = np.asarray(xi_table, dtype=float)[s][:, None]
    return phi_base * (1.0 - np.exp(-beta1 * np.power(c[:, None], beta2) * xi))


def fidelity_generative(
    phi_split: np.ndarray, rho_gen: np.ndarray, c: np.ndarray, eta_gen: float
) -> np.ndarray:
    """Eq. (11): Phi = Phi_split [1 + eta_gen rho_gen (1 - c)].

    Not clipped to 1, as in the paper (flagged: Phi can exceed Phi_base).
    """
    return phi_split * (1.0 + eta_gen * rho_gen[:, None] * (1.0 - c[:, None]))


def hallucination_risk(rho_gen: np.ndarray, c: np.ndarray, zeta: np.ndarray) -> np.ndarray:
    """Eq. (12): Risk_o = rho_gen (1 - c) zeta_o."""
    return rho_gen[:, None] * (1.0 - c[:, None]) * zeta


def tracking_iou(
    v_hat_rel: np.ndarray,
    sigma_v: np.ndarray,
    r: np.ndarray,
    latency_s: np.ndarray,
    width: np.ndarray,
    height: np.ndarray,
    kappa: float,
    eps: float,
) -> np.ndarray:
    """Eq. (13): IoU = max(0, 1 - (|v_hat| + kappa sigma_v)(1/r + T) / min(W, H)).

    The absolute value of the (signed) velocity estimate is used (flagged).
    """
    displacement = (np.abs(v_hat_rel) + kappa * sigma_v[:, None]) * (
        1.0 / np.maximum(r, eps) + latency_s
    )[:, None]
    return np.maximum(0.0, 1.0 - displacement / np.minimum(width, height))


def mission_utility(
    weight: np.ndarray, phi: np.ndarray, iou: np.ndarray, alpha: np.ndarray, aoi: np.ndarray
) -> np.ndarray:
    """Eq. (14): U_i = sum_o w_o Phi_o IoU_o exp(-alpha_o Delta_i)."""
    return np.sum(weight * phi * iou * np.exp(-alpha * aoi[:, None]), axis=1)
