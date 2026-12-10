"""PPO / MAPPO update (paper Sec. XI-D; spec Phase 5, 10.4-10.7).

MAPPO structure: one actor shared by all AMMs (parameter sharing); each AMM keeps its own
local observation; the critic sees the global state; execution is decentralised.
The reward is the shared team reward, so every AMM in slot t uses the same advantage A_t.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch import nn

from algorithms.buffer import RolloutBuffer


@dataclass(frozen=True)
class PPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    lr_actor: float = 3e-4
    lr_critic: float = 1e-3
    epochs: int = 4
    minibatch_steps: int = 32
    max_grad_norm: float = 0.5
    normalize_advantage: bool = True
    target_kl: Optional[float] = None
    warmup_steps: int = 64
    value_norm: bool = True
    value_norm_decay: float = 0.99

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "PPOConfig":
        c = cls(**{k: cfg["ppo"][k] for k in cls.__dataclass_fields__})
        c.validate()
        return c

    def validate(self) -> None:
        if not (0 <= self.gamma <= 1 and 0 <= self.gae_lambda <= 1):
            raise ValueError("gamma and gae_lambda must lie in [0, 1]")
        if not 0 < self.clip_eps < 1:
            raise ValueError("clip_eps must lie in (0, 1)")
        if self.epochs < 1 or self.minibatch_steps < 1 or self.warmup_steps < 0:
            raise ValueError("epochs and minibatch_steps must be >= 1, warmup_steps >= 0")
        if min(self.lr_actor, self.lr_critic) <= 0 or self.max_grad_norm <= 0:
            raise ValueError("learning rates and max_grad_norm must be > 0")
        if self.entropy_coef < 0 or self.value_coef < 0:
            raise ValueError("loss coefficients must be >= 0")
        if not 0 <= self.value_norm_decay < 1:
            raise ValueError("value_norm_decay must lie in [0, 1)")
        if self.target_kl is not None and self.target_kl <= 0:
            raise ValueError("target_kl must be > 0 or null")


def clipped_surrogate(ratio: torch.Tensor, adv: torch.Tensor, clip_eps: float) -> torch.Tensor:
    """J_clip = E[min(ratio*A, clip(ratio, 1-eps, 1+eps)*A)]  (spec 10.5). ``adv`` broadcasts."""
    return torch.minimum(ratio * adv, ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv).mean()


def expand_advantage(adv: torch.Tensor, n_amm: int) -> torch.Tensor:
    """(B,) per-slot team advantage -> (B*N,) aligned with ``local.reshape(B*N, D)`` (row b*N+i)."""
    return adv.repeat_interleave(n_amm)


def make_optimizers(actor: nn.Module, critic: nn.Module, cfg: PPOConfig):
    return (torch.optim.Adam(actor.parameters(), lr=cfg.lr_actor),
            torch.optim.Adam(critic.parameters(), lr=cfg.lr_critic))


def ppo_update(actor, critic, buffer: RolloutBuffer, opt_actor, opt_critic,
               cfg: PPOConfig, rng: np.random.Generator) -> Dict[str, float]:
    """K epochs of clipped-PPO actor updates and critic regression on a finished buffer.

    Actor loss  = -J_clip - entropy_coef * H(pi)
    Critic loss = value_coef * mean (V_phi(x_t) - R_hat_t)^2                (spec 10.6)
    Returns averaged diagnostics (finite or an exception is raised).
    """
    if buffer.advantage is None:
        raise RuntimeError("buffer.finish() must be called before ppo_update")
    if cfg.value_norm:                      # fit the target statistics on this rollout's returns
        critic.value_norm.update(torch.as_tensor(buffer.returns.astype(np.float32)))
    stats = {k: [] for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac",
                             "ratio_mean", "actor_grad_norm", "critic_grad_norm")}
    stop = False
    epochs_run = 0
    for _ in range(cfg.epochs):
        epochs_run += 1
        kls = []
        for mb in buffer.iter_minibatches(cfg.minibatch_steps, rng,
                                          normalize_advantage=cfg.normalize_advantage):
            B, N, D = mb["local"].shape
            obs = mb["local"].reshape(B * N, D)
            ev = actor.evaluate(obs, mb["split"].reshape(-1), mb["ap"].reshape(B * N, -1),
                                mb["z"].reshape(B * N, -1))
            log_ratio = ev.log_prob - mb["old_logp"].reshape(-1)
            ratio = log_ratio.exp()                                  # pi_theta / pi_theta_old
            adv = expand_advantage(mb["adv"], N)                     # same team advantage per AMM
            entropy = actor.entropy(obs).mean()
            policy_loss = -clipped_surrogate(ratio, adv, cfg.clip_eps)
            actor_loss = policy_loss - cfg.entropy_coef * entropy
            opt_actor.zero_grad()
            actor_loss.backward()
            a_gn = nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm)

            target = critic.value_norm.normalize(mb["ret"]) if cfg.value_norm else mb["ret"]
            value_loss = (critic(mb["glob"]) - target).pow(2).mean()
            opt_critic.zero_grad()
            (cfg.value_coef * value_loss).backward()
            c_gn = nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)

            for name, t in (("policy_loss", policy_loss), ("value_loss", value_loss),
                            ("entropy", entropy), ("actor_grad_norm", a_gn),
                            ("critic_grad_norm", c_gn)):
                if not torch.isfinite(t):
                    raise FloatingPointError(f"non-finite {name}")
            opt_actor.step()
            opt_critic.step()
            with torch.no_grad():
                kl = ((ratio - 1) - log_ratio).mean().item()        # k3 estimator of KL(old||new)
                kls.append(kl)
                stats["approx_kl"].append(kl)
                stats["clip_frac"].append(((ratio - 1).abs() > cfg.clip_eps).float().mean().item())
                stats["ratio_mean"].append(ratio.mean().item())
            stats["policy_loss"].append(policy_loss.item())
            stats["value_loss"].append(value_loss.item())
            stats["entropy"].append(entropy.item())
            stats["actor_grad_norm"].append(float(a_gn))
            stats["critic_grad_norm"].append(float(c_gn))
        if cfg.target_kl is not None and np.mean(kls) > 1.5 * cfg.target_kl:
            stop = True
        if stop:
            break
    out = {k: float(np.mean(v)) for k, v in stats.items()}
    out["epochs_run"] = float(epochs_run)
    return out
