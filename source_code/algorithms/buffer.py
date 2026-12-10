"""Rollout buffer with TD residuals and GAE (paper Sec. XI-D; spec Phase 5, 10.1-10.3).

One entry per environment slot ``t``. Each slot carries all N AMMs (shared team reward), so
the actor sees N samples per slot while the centralised critic sees one global state per slot.

Episode boundaries: the environment only ever *truncates* (fixed horizon). A truncated episode
is bootstrapped from ``V(next_state)``, while the GAE recursion is cut so no advantage leaks
into the next episode. A true termination would zero the bootstrap.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch

from algorithms.primal_dual import CONSTRAINT_KEYS
from environment.sage_env import ACTION_KEYS


def compute_gae(rewards: np.ndarray, values: np.ndarray, next_values: np.ndarray,
                terminated: np.ndarray, episode_end: np.ndarray,
                gamma: float, lam: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """TD residuals, GAE advantages and lambda-returns.

    delta_t = r_t + gamma * (1 - terminated_t) * V(x_{t+1}) - V(x_t)         (spec 10.2)
    A_t     = delta_t + gamma*lam * (1 - episode_end_t) * A_{t+1}            (spec 10.3)
    R_t     = A_t + V(x_t)

    ``next_values[t]`` is V of the state reached after slot t (the true next state, also at an
    episode end), so truncation bootstraps correctly.
    """
    r, v, nv = (np.asarray(a, dtype=np.float64) for a in (rewards, values, next_values))
    term, end = np.asarray(terminated, dtype=bool), np.asarray(episode_end, dtype=bool)
    if not (r.shape == v.shape == nv.shape == term.shape == end.shape and r.ndim == 1):
        raise ValueError("rewards, values, next_values, terminated, episode_end must be equal-length 1-D")
    if not 0.0 <= gamma <= 1.0 or not 0.0 <= lam <= 1.0:
        raise ValueError("gamma and lambda must lie in [0, 1]")
    if not (np.isfinite(r).all() and np.isfinite(v).all() and np.isfinite(nv).all()):
        raise FloatingPointError("non-finite reward or value in GAE input")
    if np.any(term & ~end):
        raise ValueError("a terminated slot must also be an episode end")
    delta = r + gamma * (~term) * nv - v
    adv = np.zeros_like(delta)
    running = 0.0
    for t in range(len(delta) - 1, -1, -1):
        running = delta[t] + gamma * lam * (0.0 if end[t] else running)
        adv[t] = running
    return delta, adv, adv + v


class RolloutBuffer:
    """Fixed-capacity on-policy buffer. ``add`` one slot at a time, ``finish`` once full."""

    def __init__(self, capacity: int, n_amm: int, n_ap: int, obs_dim: int, global_dim: int) -> None:
        if min(capacity, n_amm, n_ap, obs_dim, global_dim) <= 0:
            raise ValueError("buffer dimensions must be positive")
        self.capacity, self.n_amm, self.n_ap = capacity, n_amm, n_ap
        self.obs_dim, self.global_dim = obs_dim, global_dim
        self.clear()

    def clear(self) -> None:
        c, n, m = self.capacity, self.n_amm, self.n_ap
        self.glob = np.zeros((c, self.global_dim), np.float32)
        self.next_glob = np.zeros((c, self.global_dim), np.float32)
        self.local = np.zeros((c, n, self.obs_dim), np.float32)
        self.split = np.zeros((c, n), np.int64)
        self.ap = np.zeros((c, n, m), np.float32)
        self.z = np.zeros((c, n, 10), np.float32)
        self.logp = np.zeros((c, n), np.float32)
        self.reward = np.zeros(c, np.float64)
        self.value = np.zeros(c, np.float64)
        self.terminated = np.zeros(c, bool)
        self.episode_end = np.zeros(c, bool)
        self.costs = {k: np.zeros(c, np.float64) for k in CONSTRAINT_KEYS}
        self.executed: Dict[str, np.ndarray] = {}
        self.size = 0
        self.advantage: Optional[np.ndarray] = None
        self.returns: Optional[np.ndarray] = None
        self.delta: Optional[np.ndarray] = None

    @property
    def full(self) -> bool:
        return self.size == self.capacity

    def add(self, *, glob, local, split, ap, z, logp, executed: Mapping[str, np.ndarray],
            reward: float, costs: Mapping[str, float], value: float, next_glob,
            terminated: bool, truncated: bool) -> None:
        if self.full:
            raise RuntimeError("rollout buffer is full; call finish()/clear() first")
        if not np.isfinite(reward):
            raise FloatingPointError("non-finite reward")
        i = self.size
        for name, arr, target in (("glob", glob, self.glob), ("next_glob", next_glob, self.next_glob),
                                  ("local", local, self.local), ("split", split, self.split),
                                  ("ap", ap, self.ap), ("z", z, self.z), ("logp", logp, self.logp)):
            arr = np.asarray(arr)
            if arr.shape != target.shape[1:]:
                raise ValueError(f"{name} has shape {arr.shape}, expected {target.shape[1:]}")
            if not np.isfinite(arr).all():
                raise FloatingPointError(f"non-finite {name}")
            target[i] = arr
        missing = [k for k in ACTION_KEYS if k not in executed]
        if missing:
            raise KeyError(f"executed action is missing keys {missing}")
        for k in ACTION_KEYS:
            a = np.asarray(executed[k])
            if k not in self.executed:
                self.executed[k] = np.zeros((self.capacity,) + a.shape, a.dtype)
            self.executed[k][i] = a
        if set(costs) != set(CONSTRAINT_KEYS):
            raise KeyError(f"costs must define exactly {CONSTRAINT_KEYS}")
        for k in CONSTRAINT_KEYS:
            self.costs[k][i] = float(costs[k])
        self.reward[i], self.value[i] = float(reward), float(value)
        self.terminated[i] = bool(terminated)
        self.episode_end[i] = bool(terminated or truncated)
        self.size += 1

    def update_last_next_glob(self, next_glob) -> None:
        """Overwrite the next global state of the most recent slot.

        Needed by SAGE-MAPPO: the virtual queues are updated AFTER the transition is stored
        (Algorithm 2), but the bootstrap state x_{t+1} must contain Q(t+1).
        """
        if self.size == 0:
            raise RuntimeError("buffer is empty")
        arr = np.asarray(next_glob)
        if arr.shape != (self.global_dim,) or not np.isfinite(arr).all():
            raise ValueError("next_glob must be a finite vector of the global-state size")
        self.next_glob[self.size - 1] = arr

    def finish(self, critic, gamma: float, lam: float) -> None:
        """Compute V(x_{t+1}), TD residuals, GAE advantages and returns (needs a full buffer)."""
        if not self.full:
            raise RuntimeError("finish() requires a full buffer")
        with torch.no_grad():
            nv = critic.value(torch.as_tensor(self.next_glob)).double().numpy()
        self.delta, self.advantage, self.returns = compute_gae(
            self.reward, self.value, nv, self.terminated, self.episode_end, gamma, lam)

    def mean_costs(self) -> Dict[str, float]:
        """Batch-average constraint cost G_hat_k over the stored rollout (input to Eq. (35))."""
        if self.size == 0:
            raise ValueError("empty buffer")
        return {k: float(self.costs[k][: self.size].mean()) for k in CONSTRAINT_KEYS}

    def iter_minibatches(self, steps_per_batch: int, rng: np.random.Generator, *,
                         normalize_advantage: bool = True):
        """Yield dicts of tensors for random minibatches of whole slots."""
        if self.advantage is None:
            raise RuntimeError("call finish() before iterating")
        if steps_per_batch <= 0:
            raise ValueError("steps_per_batch must be > 0")
        adv = self.advantage.astype(np.float32)
        if normalize_advantage:                      # over all T slots (shared by the N AMMs)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        order = rng.permutation(self.capacity)
        for start in range(0, self.capacity, steps_per_batch):
            idx = order[start:start + steps_per_batch]
            yield {
                "idx": idx,
                "glob": torch.as_tensor(self.glob[idx]),
                "local": torch.as_tensor(self.local[idx]),          # (B, N, obs)
                "split": torch.as_tensor(self.split[idx]),
                "ap": torch.as_tensor(self.ap[idx]),
                "z": torch.as_tensor(self.z[idx]),
                "old_logp": torch.as_tensor(self.logp[idx]),        # (B, N)
                "adv": torch.as_tensor(adv[idx]),                   # (B,)
                "ret": torch.as_tensor(self.returns[idx].astype(np.float32)),
            }
