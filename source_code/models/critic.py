"""Centralised critic V_phi(global state) (spec Phase 4, 9.7). Used only during training."""

from __future__ import annotations

from typing import Any, Dict, Sequence

import torch
from torch import nn

from models.actor import init_linear, make_mlp
from models.normalizer import RunningNormalizer, ValueNormalizer


class CentralizedCritic(nn.Module):
    def __init__(self, global_dim: int, *, hidden: Sequence[int] = (256, 256),
                 activation: str = "tanh", obs_clip: float = 10.0, ortho_init: bool = True,
                 value_norm_decay: float = 0.99) -> None:
        super().__init__()
        if global_dim <= 0:
            raise ValueError("global_dim must be > 0")
        self.global_dim = global_dim
        self.norm = RunningNormalizer(global_dim, obs_clip)
        self.value_norm = ValueNormalizer(value_norm_decay)
        self.body = make_mlp([global_dim, *hidden], activation)
        self.value_head = nn.Linear(hidden[-1], 1)
        if ortho_init:
            import numpy as np
            for m in self.body:
                if isinstance(m, nn.Linear):
                    init_linear(m, float(np.sqrt(2.0)))
            init_linear(self.value_head, 1.0)

    @classmethod
    def from_config(cls, cfg: Dict[str, Any], global_dim: int) -> "CentralizedCritic":
        m = cfg["model"]
        return cls(global_dim, hidden=m["critic_hidden"], activation=m["activation"],
                   obs_clip=float(m["obs_clip"]), ortho_init=bool(m["ortho_init"]),
                   value_norm_decay=float(cfg["ppo"]["value_norm_decay"]))

    def value(self, state: torch.Tensor) -> torch.Tensor:
        """State values in REAL units (denormalised); used for GAE and bootstrapping."""
        return self.value_norm.denormalize(self(state))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """(B, global_dim) -> (B,) NORMALISED state values (what the critic is trained on)."""
        if state.dim() != 2 or state.shape[1] != self.global_dim:
            raise ValueError(f"state must have shape (B, {self.global_dim}), got {tuple(state.shape)}")
        if not torch.isfinite(state).all():
            raise ValueError("non-finite global state")
        return self.value_head(self.body(self.norm(state))).squeeze(-1)


class LocalCritic(CentralizedCritic):
    """Per-agent critic V_i(o_i) on the agent's OWN local observation (Independent PPO).

    Structurally the same network as :class:`CentralizedCritic`; the difference is its input
    (a local observation instead of the global state), which is why Independent PPO has no
    centralised information in training.
    """

    @classmethod
    def from_config(cls, cfg: Dict[str, Any], obs_dim: int) -> "LocalCritic":  # type: ignore[override]
        m = cfg["model"]
        return cls(obs_dim, hidden=m["critic_hidden"], activation=m["activation"],
                   obs_clip=float(m["obs_clip"]), ortho_init=bool(m["ortho_init"]),
                   value_norm_decay=float(cfg["ppo"]["value_norm_decay"]))
