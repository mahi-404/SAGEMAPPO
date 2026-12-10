"""Running mean/std input normaliser (implementation detail; the paper does not specify one).

The raw environment state mixes dB gains (~-80), AoI/queues (~1) and capacities (~1e7-1e11),
so the networks standardise their inputs. Statistics are updated only by an explicit
``update`` call (the Phase-5 trainer), never inside ``forward``, so evaluation is deterministic.
"""

from __future__ import annotations

import torch
from torch import nn


class RunningNormalizer(nn.Module):
    def __init__(self, dim: int, clip: float = 10.0, eps: float = 1e-8) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError("dim must be > 0")
        if clip <= 0:
            raise ValueError("clip must be > 0")
        self.clip, self.eps = float(clip), float(eps)
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        """Parallel (Chan et al.) update with a batch ``x`` of shape (B, dim)."""
        x = x.detach().reshape(-1, self.mean.numel()).to(self.mean.dtype)
        if not torch.isfinite(x).all():
            raise FloatingPointError("non-finite values passed to RunningNormalizer.update")
        n = float(x.shape[0])
        if n == 0:
            return
        b_mean, b_var = x.mean(0), x.var(0, unbiased=False)
        tot = self.count + n
        delta = b_mean - self.mean
        new_mean = self.mean + delta * n / tot
        m2 = self.var * self.count + b_var * n + delta.pow(2) * self.count * n / tot
        self.mean.copy_(new_mean)
        self.var.copy_(m2 / tot)
        self.count.copy_(tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = (x - self.mean) / torch.sqrt(self.var + self.eps)
        return z.clamp(-self.clip, self.clip)


class ValueNormalizer(nn.Module):
    """Debiased-EMA normaliser of value targets (as in MAPPO's ``ValueNorm``).

    The critic regresses *normalised* returns; ``denormalize`` recovers real units for GAE.
    Needed because the Lyapunov reward is O(V * utility) ~ 1e3 per slot, so raw returns are
    O(1e5) and an unnormalised critic cannot fit them. Identity until the first ``update``.
    """

    def __init__(self, decay: float = 0.99, eps: float = 1e-6) -> None:
        super().__init__()
        if not 0.0 <= decay < 1.0:
            raise ValueError("decay must lie in [0, 1)")
        self.decay, self.eps = float(decay), float(eps)
        self.register_buffer("mean_ema", torch.zeros(()))
        self.register_buffer("sq_ema", torch.zeros(()))
        self.register_buffer("weight", torch.zeros(()))

    @property
    def mean(self) -> torch.Tensor:
        return self.mean_ema / self.weight if self.weight > 0 else torch.zeros(())

    @property
    def std(self) -> torch.Tensor:
        if self.weight <= 0:
            return torch.ones(())
        var = self.sq_ema / self.weight - self.mean.pow(2)
        return torch.sqrt(var.clamp_min(self.eps))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.detach().reshape(-1).to(self.mean_ema.dtype)
        if x.numel() == 0:
            return
        if not torch.isfinite(x).all():
            raise FloatingPointError("non-finite values passed to ValueNormalizer.update")
        d = self.decay
        self.mean_ema.mul_(d).add_((1 - d) * x.mean())
        self.sq_ema.mul_(d).add_((1 - d) * x.pow(2).mean())
        self.weight.mul_(d).add_(1 - d)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def denormalize(self, v: torch.Tensor) -> torch.Tensor:
        return v * self.std + self.mean
