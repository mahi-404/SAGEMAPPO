"""Scenario dynamics: mobility, shadowing and tracked-object generation.

Everything here is a SIMULATION ASSUMPTION; the paper only requires a known
large-scale gain and a set of tracked objects with class-dependent parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ObjectClasses:
    """Per-class parameters (arrays indexed by class id)."""

    names: tuple
    critical: np.ndarray
    phi_base: np.ndarray
    weight: np.ndarray
    alpha: np.ndarray
    zeta: np.ndarray
    phi_min: np.ndarray
    prob: np.ndarray

    @classmethod
    def from_config(cls, classes: Sequence[dict]) -> "ObjectClasses":
        if not classes:
            raise ValueError("at least one object class is required")
        prob = np.array([c["prob"] for c in classes], dtype=float)
        if np.any(prob < 0) or prob.sum() <= 0:
            raise ValueError("class probabilities must be non-negative with positive sum")
        return cls(
            names=tuple(c["name"] for c in classes),
            critical=np.array([bool(c["critical"]) for c in classes]),
            phi_base=np.array([c["phi_base"] for c in classes], dtype=float),
            weight=np.array([c["weight"] for c in classes], dtype=float),
            alpha=np.array([c["alpha"] for c in classes], dtype=float),
            zeta=np.array([c["zeta"] for c in classes], dtype=float),
            phi_min=np.array([c["phi_min"] for c in classes], dtype=float),
            prob=prob / prob.sum(),
        )


@dataclass(frozen=True)
class ObjectBatch:
    """Tracked objects of every AMM for one slot, all arrays ``(N, K)``."""

    class_idx: np.ndarray
    v_rel: np.ndarray
    width: np.ndarray
    height: np.ndarray

    def take(self, table: np.ndarray) -> np.ndarray:
        """Look up a per-class parameter for every object."""
        return table[self.class_idx]


def generate_objects(
    rng: np.random.Generator,
    n_amm: int,
    n_obj: int,
    classes: ObjectClasses,
    v_range: Sequence[float],
    size_range: Sequence[float],
) -> ObjectBatch:
    """Draw the tracked-object set O_{i,t} for every AMM."""
    shape = (n_amm, n_obj)
    return ObjectBatch(
        class_idx=rng.choice(len(classes.names), size=shape, p=classes.prob),
        v_rel=rng.uniform(v_range[0], v_range[1], size=shape),
        width=rng.uniform(size_range[0], size_range[1], size=shape),
        height=rng.uniform(size_range[0], size_range[1], size=shape),
    )


def ap_positions(n_ap: int, area_m: float) -> np.ndarray:
    """Deterministic AP layout: a ring around the cell centre (centre for M=1)."""
    centre = np.array([area_m / 2.0, area_m / 2.0])
    if n_ap == 1:
        return centre[None, :]
    angles = 2.0 * np.pi * np.arange(n_ap) / n_ap
    ring = 0.4 * area_m * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    return centre + ring


def init_amm_positions(rng: np.random.Generator, n_amm: int, area_m: float) -> np.ndarray:
    return rng.uniform(0.0, area_m, size=(n_amm, 2))


def step_amm_positions(
    rng: np.random.Generator, pos: np.ndarray, speed_mps: float, slot_s: float, area_m: float
) -> np.ndarray:
    """Random-heading walk, clipped to the cell."""
    heading = rng.uniform(0.0, 2.0 * np.pi, size=len(pos))
    step = speed_mps * slot_s * np.stack([np.cos(heading), np.sin(heading)], axis=1)
    return np.clip(pos + step, 0.0, area_m)


def distances(amm_pos: np.ndarray, ap_pos: np.ndarray) -> np.ndarray:
    """Euclidean AMM-AP distances, shape ``(N, M)``."""
    return np.linalg.norm(amm_pos[:, None, :] - ap_pos[None, :, :], axis=-1)


def step_shadowing(
    rng: np.random.Generator, shadow_db: np.ndarray, corr: float, std_db: float
) -> np.ndarray:
    """AR(1) shadowing in dB with stationary standard deviation ``std_db``."""
    innovation = rng.standard_normal(shadow_db.shape) * std_db * np.sqrt(1.0 - corr**2)
    return corr * shadow_db + innovation
