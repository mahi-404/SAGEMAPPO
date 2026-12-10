"""Split-inference workload and latency model (paper Sec. IV, Eqs. (5)-(8)).

Split convention (paper Remark 2): ``s`` is the index of the LAST layer executed
on-device. ``s = 0`` -> raw-frame offload, ``s = L`` -> fully local.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass(frozen=True)
class DNNProfile:
    """Per-layer workload W(l), l=1..L (FLOPs) and tensor sizes D(l), l=0..L (bits).

    ``D[0]`` is the raw frame size D_raw.
    """

    workload_flops: np.ndarray
    output_bits: np.ndarray

    def __post_init__(self) -> None:
        w = np.asarray(self.workload_flops, dtype=float)
        d = np.asarray(self.output_bits, dtype=float)
        if w.ndim != 1 or len(w) < 1:
            raise ValueError("workload_flops must be a non-empty 1-D array")
        if len(d) != len(w) + 1:
            raise ValueError(
                f"output_bits must have L+1={len(w) + 1} entries (D(0..L)), got {len(d)}"
            )
        if np.any(w <= 0) or np.any(d <= 0):
            raise ValueError("workloads and tensor sizes must be strictly positive")
        object.__setattr__(self, "workload_flops", w)
        object.__setattr__(self, "output_bits", d)

    @property
    def L(self) -> int:
        return len(self.workload_flops)

    @property
    def _cum(self) -> np.ndarray:
        return np.concatenate([[0.0], np.cumsum(self.workload_flops)])

    def check_split(self, s: np.ndarray) -> np.ndarray:
        """Validate that ``s`` holds integers in {0..L}; return as int array."""
        s_arr = np.asarray(s)
        if not np.issubdtype(s_arr.dtype, np.integer):
            if np.any(s_arr != np.round(s_arr)):
                raise ValueError("split point must be integer-valued")
            s_arr = s_arr.astype(int)
        if np.any(s_arr < 0) or np.any(s_arr > self.L):
            raise ValueError(f"split point must lie in {{0..{self.L}}}, got {s_arr}")
        return s_arr

    def local_workload(self, s: np.ndarray) -> np.ndarray:
        """Eq. (5): C_{1:s} = sum_{l=1}^{s} W(l)  (zero for s = 0)."""
        return self._cum[self.check_split(s)]

    def remote_workload(self, s: np.ndarray) -> np.ndarray:
        """Eq. (5): C_{s+1:L} = sum_{l=s+1}^{L} W(l)  (zero for s = L)."""
        s_arr = self.check_split(s)
        return self._cum[-1] - self._cum[s_arr]

    def tx_bits(self, s: np.ndarray, c: np.ndarray) -> np.ndarray:
        """Eq. (6): D_raw*c (s=0), D(s)*c (0<s<L), 0 (s=L)."""
        s_arr = self.check_split(s)
        size = self.output_bits[s_arr]
        return np.where(s_arr < self.L, size * c, 0.0)


def mec_utilization(
    r: np.ndarray, remote_flops: np.ndarray, f_mec: np.ndarray, offload: np.ndarray, eps: float
) -> np.ndarray:
    """Eq. (8): rho = r * C_{s+1:L} / f_mec, active only while offloading (s < L)."""
    rho = r * remote_flops / np.maximum(f_mec, eps)
    return np.where(offload, rho, 0.0)


def mec_queue_delay(
    rho: np.ndarray,
    remote_flops: np.ndarray,
    f_mec: np.ndarray,
    offload: np.ndarray,
    q_cap_s: float,
    eps: float,
) -> np.ndarray:
    """Eq. (8): M/D/1 queueing delay q = rho / (2 (f_mec / C) (1 - rho)).

    Zero when not offloading; ``q_cap_s`` when rho >= 1 (unstable queue, flagged
    separately by the C11 queue-stability violation).
    """
    mu = np.maximum(f_mec, eps) / np.maximum(remote_flops, eps)
    stable = rho < 1.0
    q = rho / (2.0 * mu * np.maximum(1.0 - rho, eps))
    q = np.where(stable, np.minimum(q, q_cap_s), q_cap_s)
    return np.where(offload, q, 0.0)


def compute_latency(
    *,
    local_flops: np.ndarray,
    remote_flops: np.ndarray,
    tx_bits: np.ndarray,
    offload: np.ndarray,
    f_loc: np.ndarray,
    f_mec: np.ndarray,
    f_mec_gen: np.ndarray,
    rho_gen: np.ndarray,
    rate_ul: np.ndarray,
    rate_dl: np.ndarray,
    queue_delay: np.ndarray,
    eta_loc: float,
    c_gen_flops: float,
    s_meta_bits: float,
    cap_s: float,
    eps: float,
) -> Dict[str, np.ndarray]:
    """Eq. (7): end-to-end per-frame latency T_{i,t} and its components.

    T = C_{1:s}/(eta f_loc)
        + I{s<L} [ D_tx/R_ul + rho_gen C_gen/f_gen + C_{s+1:L}/f_mec + S_meta/R_dl + q ]

    Interpretation (flagged): the indicator I{s<L} is applied to every
    offload-related term, since uplink, remote compute, downlink and MEC queueing
    do not exist for fully-local execution. Each component and the total are capped
    at ``cap_s`` to keep values finite when a resource is (numerically) zero.
    """
    local = local_flops / (eta_loc * np.maximum(f_loc, eps))
    uplink = np.where(offload, tx_bits / np.maximum(rate_ul, eps), 0.0)
    gen = np.where(offload, rho_gen * c_gen_flops / np.maximum(f_mec_gen, eps), 0.0)
    remote = np.where(offload, remote_flops / np.maximum(f_mec, eps), 0.0)
    downlink = np.where(offload, s_meta_bits / np.maximum(rate_dl, eps), 0.0)
    queue = np.where(offload, queue_delay, 0.0)

    comps = {
        "local": local,
        "uplink": uplink,
        "gen": gen,
        "remote": remote,
        "downlink": downlink,
        "queue": queue,
    }
    comps = {k: np.minimum(v, cap_s) for k, v in comps.items()}
    comps["total"] = np.minimum(sum(comps.values()), cap_s)
    return comps
