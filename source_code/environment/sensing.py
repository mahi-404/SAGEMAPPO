"""ISAC velocity-sensing model (paper Sec. III-B, Eqs. (3)-(4))."""

from __future__ import annotations

import numpy as np


def sensing_variance(
    p_sens_w: np.ndarray, b_sens_hz: np.ndarray, gamma0: float, eps: float
) -> np.ndarray:
    """Eq. (3): sigma_v^2 = Gamma0 / (p_sens * b_sens).

    The product p*b is floored at ``eps`` so that zero sensing resources give a
    very large (finite) variance rather than a division by zero.
    """
    return gamma0 / np.maximum(p_sens_w * b_sens_hz, eps)


def sample_velocity_estimate(
    rng: np.random.Generator, v_rel: np.ndarray, sigma_v: np.ndarray
) -> np.ndarray:
    """Eq. (4): v_hat = v_rel + n_v, n_v ~ N(0, sigma_v^2).

    ``v_rel`` has shape ``(N, K)`` and ``sigma_v`` shape ``(N,)``.
    """
    noise = rng.standard_normal(np.shape(v_rel)) * np.asarray(sigma_v)[:, None]
    return v_rel + noise
