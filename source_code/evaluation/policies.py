"""Evaluation-time policies for the learned methods and the factory for every method (Phase 11).

Learned actors are executed with the same decentralised observation as in training and the same
feasibility projector; ``deterministic`` selects the mode of each head, otherwise actions are sampled.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from algorithms.feasibility import FeasibilityProjector
from environment.sage_env import SAGESplitEnv
from models.actor import HybridActor, to_env_action
from models.critic import CentralizedCritic, LocalCritic
from utils.checkpoint import load_model_checkpoint


class SageMAPPOPolicy:
    """Trained SAGE-MAPPO actor (CTDE: the critic is not used at execution)."""

    name = "sage_mappo"

    def __init__(self, actor: HybridActor, cfg: Dict[str, Any], deterministic: bool = True) -> None:
        self.actor, self.cfg, self.deterministic = actor, cfg, deterministic
        self.projector = None
        ab = cfg.get("ablation", {})
        self.use_projection = bool(ab.get("projection", True))
        self.mask_queues = not bool(ab.get("lyapunov_queues", True))

    @staticmethod
    def _mask(local, env):
        """Zero the queue features (layout: gain_dB (M), AoI, Q^E, Q^Delta, ...) for the no-queue ablation."""
        o = np.array(local, dtype=float, copy=True)
        o[:, env.p.n_ap + 1: env.p.n_ap + 3] = 0.0
        return o

    def reset(self, env: SAGESplitEnv) -> None:
        self.projector = FeasibilityProjector.from_config(env, self.cfg)

    def act(self, state, env, queues):
        local = self._mask(state["local"], env) if self.mask_queues else state["local"]
        o = torch.as_tensor(local, dtype=torch.float32)
        with torch.no_grad():
            out = self.actor(o, deterministic=self.deterministic)
        raw = to_env_action(env, out)
        return self.projector.project(raw, env.gamma_bar)[0] if self.use_projection else raw

    @classmethod
    def from_checkpoint(cls, run_dir, cfg, deterministic: bool = True) -> "SageMAPPOPolicy":
        env = SAGESplitEnv.from_config(cfg)
        actor = HybridActor.from_config(cfg, env.obs_dim)
        critic = CentralizedCritic.from_config(cfg, env.global_dim)
        load_model_checkpoint(Path(run_dir) / "checkpoint", actor, critic)
        actor.eval()
        return cls(actor, cfg, deterministic)


def load_independent_ppo(run_dir, cfg, deterministic: bool = True):
    """Rebuild an :class:`IndependentPPO` agent set from ``<run_dir>/checkpoint/agent_i``."""
    from baselines.independent_ppo import IndependentPPO

    ag = IndependentPPO(cfg)
    for i in range(ag.n):
        load_model_checkpoint(Path(run_dir) / "checkpoint" / f"agent_{i}", ag.actors[i], ag.critics[i])
        ag.actors[i].eval()
    return ag.as_policy(deterministic)
