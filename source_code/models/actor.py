"""Shared hybrid actor (paper Sec. XI-C; spec Phase 4, 9.1-9.6).

One network is shared by all (homogeneous) AMMs and sees only the LOCAL observation
(decentralised execution). Three heads:

1. split      Categorical(logits), s in {0..L}                        (L+1 logits)
2. AP         one score per AP -> independent Bernoulli(logit_m)      (M logits)
3. continuous squashed Gaussian, 10 normalised values in [0,1]        (CONTINUOUS_ORDER)

The joint log-probability is explicit (spec 9.5):
``log pi(a|o) = log pi_split + log pi_AP + log pi_continuous``.

The *raw* (sampled) action is what the log-probability refers to. The executed action is
the Phase-3 projection of it; the buffer stores both (Phase 5).

Modelling choices not fixed by the paper (flagged in README):
* the AP head is a product of Bernoullis over APs; the score -> {0,1} sample is then repaired
  to <= M_max APs by the projector (the paper's "scores followed by feasibility selection");
* continuous values are ``u = (tanh(z)+1)/2`` with ``z ~ Normal(mu, sigma)``; the stored raw action
  is the pre-squash ``z`` so the density can be re-evaluated exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
from torch import nn
from torch.distributions import Bernoulli, Categorical

from environment.sage_env import CONTINUOUS_ORDER
from models.normalizer import RunningNormalizer

N_CONT = len(CONTINUOUS_ORDER)
LOG2 = float(np.log(2.0))


def make_mlp(sizes: Sequence[int], activation: str) -> nn.Sequential:
    act = {"tanh": nn.Tanh, "relu": nn.ReLU}.get(activation)
    if act is None:
        raise ValueError("activation must be 'tanh' or 'relu'")
    layers: list[nn.Module] = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), act()]
    return nn.Sequential(*layers)


def init_linear(layer: nn.Linear, gain: float) -> None:
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)


def squash_log_det(z: torch.Tensor) -> torch.Tensor:
    """log |d u / d z| for u = (tanh(z)+1)/2, numerically stable: log(0.5) + log(1 - tanh^2 z)."""
    return -LOG2 + 2.0 * (LOG2 - z - nn.functional.softplus(-2.0 * z))


@dataclass
class ActorOutput:
    split: torch.Tensor      # (B,) long
    ap: torch.Tensor         # (B, M) float in {0,1}
    z: torch.Tensor          # (B, 10) pre-squash raw continuous action
    u: torch.Tensor          # (B, 10) in [0,1]
    log_prob: torch.Tensor   # (B,) joint
    logp_split: torch.Tensor
    logp_ap: torch.Tensor
    logp_cont: torch.Tensor


class HybridActor(nn.Module):
    def __init__(self, obs_dim: int, n_ap: int, n_layers: int, *,
                 hidden: Sequence[int] = (128, 128), activation: str = "tanh",
                 log_std_init: float = -0.5, log_std_min: float = -5.0,
                 log_std_max: float = 1.0, state_dependent_std: bool = False,
                 obs_clip: float = 10.0, ortho_init: bool = True) -> None:
        super().__init__()
        if min(obs_dim, n_ap, n_layers) <= 0:
            raise ValueError("obs_dim, n_ap and n_layers must be > 0")
        if not log_std_min < log_std_max:
            raise ValueError("log_std_min must be < log_std_max")
        self.obs_dim, self.n_ap, self.n_split = obs_dim, n_ap, n_layers + 1
        self.log_std_min, self.log_std_max = float(log_std_min), float(log_std_max)
        self.state_dependent_std = bool(state_dependent_std)
        self.norm = RunningNormalizer(obs_dim, obs_clip)
        self.trunk = make_mlp([obs_dim, *hidden], activation)
        h = hidden[-1]
        self.split_head = nn.Linear(h, self.n_split)
        self.ap_head = nn.Linear(h, n_ap)
        self.mu_head = nn.Linear(h, N_CONT)
        if self.state_dependent_std:
            self.log_std_head = nn.Linear(h, N_CONT)
        else:
            self.log_std = nn.Parameter(torch.full((N_CONT,), float(log_std_init)))
        if ortho_init:
            for m in self.trunk:
                if isinstance(m, nn.Linear):
                    init_linear(m, float(np.sqrt(2.0)))
            heads = [self.split_head, self.ap_head, self.mu_head]
            if self.state_dependent_std:
                heads.append(self.log_std_head)
            for m in heads:
                init_linear(m, 0.01)

    @classmethod
    def from_config(cls, cfg: Dict[str, Any], obs_dim: int) -> "HybridActor":
        m = cfg["model"]
        return cls(obs_dim, int(cfg["system"]["M_AP"]), int(cfg["system"]["DNN_LAYERS"]),
                   hidden=m["actor_hidden"], activation=m["activation"],
                   log_std_init=float(m["log_std_init"]), log_std_min=float(m["log_std_min"]),
                   log_std_max=float(m["log_std_max"]),
                   state_dependent_std=bool(m["state_dependent_std"]),
                   obs_clip=float(m["obs_clip"]), ortho_init=bool(m["ortho_init"]))

    # ------------------------------------------------------------------ #
    def _check_obs(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.dim() != 2 or obs.shape[1] != self.obs_dim:
            raise ValueError(f"obs must have shape (B, {self.obs_dim}), got {tuple(obs.shape)}")
        if not torch.isfinite(obs).all():
            raise ValueError("non-finite observation")
        return obs

    def distributions(self, obs: torch.Tensor):
        """Return (split Categorical, AP Bernoulli, mu, std) for a batch of local observations."""
        h = self.trunk(self.norm(self._check_obs(obs)))
        split_d = Categorical(logits=self.split_head(h))
        ap_d = Bernoulli(logits=self.ap_head(h))
        mu = self.mu_head(h)
        raw = self.log_std_head(h) if self.state_dependent_std else self.log_std.expand_as(mu)
        std = raw.clamp(self.log_std_min, self.log_std_max).exp()
        return split_d, ap_d, mu, std

    def forward(self, obs: torch.Tensor, deterministic: bool = False) -> ActorOutput:
        """Sample (or take the mode of) a hybrid action and return its joint log-probability."""
        split_d, ap_d, mu, std = self.distributions(obs)
        if deterministic:
            split = split_d.probs.argmax(-1)
            ap = (ap_d.probs > 0.5).float()
            z = mu
        else:
            split = split_d.sample()
            ap = ap_d.sample()
            z = (mu + std * torch.randn_like(mu)).detach()
        return self._pack(split_d, ap_d, mu, std, split, ap, z)

    def evaluate(self, obs: torch.Tensor, split: torch.Tensor, ap: torch.Tensor,
                 z: torch.Tensor) -> ActorOutput:
        """Re-evaluate stored raw actions under the CURRENT policy (needed for the PPO ratio)."""
        split_d, ap_d, mu, std = self.distributions(obs)
        if split.shape != obs.shape[:1] or ap.shape != (obs.shape[0], self.n_ap) \
                or z.shape != (obs.shape[0], N_CONT):
            raise ValueError("split/ap/z shapes do not match the observation batch")
        if split.min() < 0 or split.max() >= self.n_split:
            raise ValueError("split out of range")
        return self._pack(split_d, ap_d, mu, std, split.long(), ap.float(), z)

    def _pack(self, split_d, ap_d, mu, std, split, ap, z) -> ActorOutput:
        logp_split = split_d.log_prob(split)
        logp_ap = ap_d.log_prob(ap).sum(-1)
        gauss = (-0.5 * ((z - mu) / std).pow(2) - std.log() - 0.5 * float(np.log(2 * np.pi)))
        logp_cont = (gauss - squash_log_det(z)).sum(-1)   # change of variables z -> u
        return ActorOutput(split=split, ap=ap, z=z, u=(torch.tanh(z) + 1.0) * 0.5,
                           log_prob=logp_split + logp_ap + logp_cont,
                           logp_split=logp_split, logp_ap=logp_ap, logp_cont=logp_cont)

    def entropy(self, obs: torch.Tensor) -> torch.Tensor:
        """Entropy of the hybrid policy, shape (B,) (spec 9.6).

        H = H(split) + sum_m H(Bernoulli_m) + sum_d H(Normal_d).
        The continuous term is the entropy of the PRE-squash Gaussian, a differentiable
        surrogate: the exact entropy of ``u = (tanh z + 1)/2`` has no closed form
        (it differs by the expected log-Jacobian, E[log|du/dz|] <= 0).
        """
        split_d, ap_d, _, std = self.distributions(obs)
        gauss_h = (0.5 + 0.5 * float(np.log(2 * np.pi)) + std.log()).sum(-1)
        return split_d.entropy() + ap_d.entropy().sum(-1) + gauss_h


def to_env_action(env, out: ActorOutput) -> Dict[str, np.ndarray]:
    """Map one decision step's actor output (batch = the N AMMs) to the env's physical action
    dict (Eqs. (42)-(44) etc. via ``env.normalized_to_physical``). Coupled constraints are NOT
    enforced here; that is the Phase-3 projector's job."""
    return env.normalized_to_physical(out.split.cpu().numpy(), out.ap.cpu().numpy(),
                                      out.u.detach().cpu().numpy().astype(float))
