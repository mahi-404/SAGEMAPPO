"""Baseline 4 (optional): random actions passed through the feasibility projection (spec Phase 10).

A sanity-check baseline only: it shows what the environment and the projector give WITHOUT any
decision-making, so a method that cannot beat it is not learning anything useful. It is not a
sophisticated competitor and must not be presented as one.

Raw actions are drawn uniformly: split uniform on {0..L}; each AP "selected" with probability
``ap_prob``; every normalised continuous value uniform on [0, 1] (then mapped to physical units by
the environment's own mapping). The Phase-3 projector then repairs the joint action. The policy
owns its random generator, so it never touches the environment's random stream (all methods see the
same scenarios) and a fixed seed reproduces the same action sequence.

Unlike ``SAGESplitEnv.sample_feasible_action`` (feasible by construction), these raw actions are
generally infeasible before projection, which is the point of the spec's wording.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from algorithms.feasibility import FeasibilityProjector
from environment.sage_env import CONTINUOUS_ORDER, SAGESplitEnv


class RandomFeasible:
    name = "random_projected"

    def __init__(self, env: SAGESplitEnv, cfg: Dict[str, Any], seed: int | None = None) -> None:
        r = cfg["random_baseline"]
        self.p_ap = float(r["ap_prob"])
        if not 0.0 <= self.p_ap <= 1.0:
            raise ValueError("random_baseline.ap_prob must lie in [0, 1]")
        base = int(cfg["experiment"]["seed"] if seed is None else seed)
        self.seed = base + int(r["seed_offset"])
        self.env = env
        self.projector = FeasibilityProjector.from_config(env, cfg)
        self.reset(env)

    def reset(self, env: SAGESplitEnv) -> None:
        self.env = env
        self.rng = np.random.default_rng(self.seed)

    def raw_action(self) -> Dict[str, np.ndarray]:
        p = self.env.p
        split = self.rng.integers(0, p.n_layers + 1, size=p.n_amm)
        ap = (self.rng.random((p.n_amm, p.n_ap)) < self.p_ap).astype(float)
        u = self.rng.random((p.n_amm, len(CONTINUOUS_ORDER)))
        return self.env.normalized_to_physical(split, ap, u)

    def act(self, state: Dict[str, np.ndarray], env: SAGESplitEnv, queues: Any = None) -> Dict[str, np.ndarray]:
        action, _ = self.projector.project(self.raw_action(), env.gamma_bar)
        return action
