"""Cell-free uplink/downlink channel model (paper Sec. III-A, Eqs. (1), (16), (24)).

Conventions
-----------
* ``assoc`` has shape ``(N, M)`` with entries in {0, 1} (indicator a_i^m).
* ``gains`` are *power* gains |h_i^m|^2 in linear units, shape ``(N, M)``.
* Rayleigh block fading: |h|^2 ~ Exp with mean equal to the large-scale gain
  gamma_bar (paper: ``|h|^2 ~ Exp(1/gamma_bar)``).
"""

from __future__ import annotations

import numpy as np

LN2 = float(np.log(2.0))
# Exponent cap used when inverting the Shannon rate, to avoid overflow in 2**x.
# Any required spectral efficiency above this is treated as "unachievable".
EXPONENT_CAP = 200.0


def noise_power_density(psd_dbm_hz: float, noise_figure_db: float) -> float:
    """Noise PSD N0 (W/Hz) including receiver noise figure."""
    return 10.0 ** ((psd_dbm_hz - 30.0) / 10.0) * 10.0 ** (noise_figure_db / 10.0)


def large_scale_gain(
    distance_m: np.ndarray,
    ref_gain_db: float,
    exponent: float,
    min_distance_m: float,
    shadowing_db: np.ndarray,
) -> np.ndarray:
    """Large-scale power gain gamma_bar (linear): log-distance path loss + shadowing.

    This is a simulation assumption (the paper only states a known large-scale gain).
    """
    d = np.maximum(distance_m, min_distance_m)
    gain_db = ref_gain_db - 10.0 * exponent * np.log10(d) + shadowing_db
    return 10.0 ** (gain_db / 10.0)


def sample_fading_power(rng: np.random.Generator, mean_gain: np.ndarray) -> np.ndarray:
    """Rayleigh block fading: |h|^2 = gamma_bar * Exp(1)."""
    return mean_gain * rng.exponential(1.0, size=np.shape(mean_gain))


def aggregate_gain(assoc: np.ndarray, gains: np.ndarray) -> np.ndarray:
    """Sum_m a_i^m |h_i^m|^2 over the serving AP set, shape ``(N,)``."""
    return np.sum(assoc * gains, axis=-1)


def sinr(
    bandwidth_hz: np.ndarray,
    power_w: np.ndarray,
    gain: np.ndarray,
    n0: float,
    interference_w: float,
    eps: float,
) -> np.ndarray:
    """SINR = p * sum_m a|h|^2 / (N0 * b + I), with b floored at ``eps``."""
    b = np.maximum(bandwidth_hz, eps)
    return power_w * gain / (n0 * b + interference_w)


def achievable_rate(
    bandwidth_hz: np.ndarray,
    power_w: np.ndarray,
    gain: np.ndarray,
    n0: float,
    interference_w: float,
    eps: float,
) -> np.ndarray:
    """Eq. (1): R = b * log2(1 + SINR). Zero rate if the bandwidth is <= eps.

    Used for the uplink (b = b_comm, I = I_ul) and, analogously, the downlink.
    """
    b = np.asarray(bandwidth_hz, dtype=float)
    snr = sinr(b, power_w, gain, n0, interference_w, eps)
    rate = b * np.log1p(np.maximum(snr, 0.0)) / LN2
    return np.where(b > eps, rate, 0.0)


def threshold_gain(
    required_rate_bps: np.ndarray,
    bandwidth_hz: np.ndarray,
    power_w: np.ndarray,
    n0: float,
    interference_w: float,
    eps: float,
) -> np.ndarray:
    """Aggregate channel gain G_th at which R(G_th) equals ``required_rate_bps``.

    Inverts Eq. (1): G_th = (2^(R/b) - 1) (N0 b + I) / p. Because R is monotone
    increasing in G, outage (T > tau_max) occurs for G < G_th (paper Sec. VII).
    """
    b = np.maximum(bandwidth_hz, eps)
    p = np.maximum(power_w, eps)
    expo = np.minimum(required_rate_bps / b, EXPONENT_CAP)
    return np.expm1(expo * LN2) * (n0 * b + interference_w) / p


def urllc_gain_limit(gamma_bar: np.ndarray, eps_urllc: float) -> np.ndarray:
    """Eq. (24): h_max = -gamma_bar * ln(1 - eps)."""
    return -np.asarray(gamma_bar, dtype=float) * np.log1p(-eps_urllc)


def outage_probability(h_th: np.ndarray, gamma_bar: np.ndarray, eps: float) -> np.ndarray:
    """LHS of Eq. (16): P(|h|^2 < h_th) = 1 - exp(-h_th / gamma_bar)."""
    return -np.expm1(-np.asarray(h_th, dtype=float) / np.maximum(gamma_bar, eps))
