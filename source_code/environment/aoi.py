"""Age-of-Information recursion (paper Sec. VI, Eq. (15))."""

from __future__ import annotations

import numpy as np


def update_aoi(
    aoi: np.ndarray, latency_s: np.ndarray, success: np.ndarray, slot_s: float
) -> np.ndarray:
    """Eq. (15): Delta_{t+1} = (Delta_t + dT)(1 - I_succ) + T * I_succ.

    On a successful delivery the age resets to the end-to-end latency of the
    delivered frame; otherwise it grows by one slot.
    """
    success = np.asarray(success, dtype=float)
    return (aoi + slot_s) * (1.0 - success) + latency_s * success
