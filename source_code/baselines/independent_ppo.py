"""Baseline 2: Independent PPO (spec Phase 8).

Each AMM owns a separate PPO learner: its own actor (no parameter sharing), its own critic on its
own local observation, its own rollout buffer, optimiser and normalisers. Compared with SAGE-MAPPO it
has
    * no centralised global critic and no shared critic,
    * no primal-dual multipliers (the safety costs are logged but never enter the reward),
    * no Lyapunov queues (not in the reward, and the queue columns of the observation stay 0).
Everything else is shared: the same environment, action space, network sizes, PPO hyperparameters
(`ppo:` block), training length, and the Phase-3 feasibility projector (it is part of the action
interface, so that executed actions respect the physical capacity limits; SAGE-MAPPO's projector
ablation is a separate experiment).

Reward (``independent_ppo.reward``): ``individual`` gives AMM i its own ``U_i - omega_E E_i``
(the base mission objective of Eq. (14)/(18) without Lyapunov terms); ``team`` gives every agent
the sum over AMMs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from algorithms.buffer import RolloutBuffer
from algorithms.feasibility import FeasibilityProjector
from algorithms.ppo import PPOConfig, make_optimizers, ppo_update
from algorithms.primal_dual import CONSTRAINT_KEYS, constraint_costs, url_mode_from_config
from environment.sage_env import SAGESplitEnv
from models.actor import HybridActor, to_env_action
from models.critic import LocalCritic
from utils.checkpoint import save_json, save_model_checkpoint
from utils.config import save_config
from utils.logger import CSVLogger
from utils.seed import set_seed

REWARD_MODES = ("individual", "team")


class IndependentPPO:
    name = "independent_ppo"

    def __init__(self, cfg: Dict[str, Any], seed: Optional[int] = None) -> None:
        self.cfg = cfg
        self.seed = int(cfg["experiment"]["seed"] if seed is None else seed)
        set_seed(self.seed)
        mode = str(cfg["independent_ppo"]["reward"])
        if mode not in REWARD_MODES:
            raise ValueError(f"independent_ppo.reward must be one of {REWARD_MODES}")
        self.reward_mode = mode
        self.ppo_cfg = PPOConfig.from_config(cfg)
        self.env = SAGESplitEnv.from_config(cfg)
        self.n = self.env.p.n_amm
        self.omega_e = float(cfg["env"]["mission"]["energy_weight"])
        self.projector = FeasibilityProjector.from_config(self.env, cfg)
        self.url_mode = url_mode_from_config(cfg)
        d = self.env.obs_dim
        self.actors: List[HybridActor] = [HybridActor.from_config(cfg, d) for _ in range(self.n)]
        self.critics: List[LocalCritic] = [LocalCritic.from_config(cfg, d) for _ in range(self.n)]
        self.opts = [make_optimizers(a, c, self.ppo_cfg) for a, c in zip(self.actors, self.critics)]
        self.horizon = int(cfg["training"]["ROLLOUT_HORIZON"])
        self.buffers = [RolloutBuffer(self.horizon, 1, self.env.p.n_ap, d, d) for _ in range(self.n)]
        self.rng = np.random.default_rng(self.seed)
        self.history: List[Dict[str, float]] = []
        self._slot_log: List[Dict[str, float]] = []
        self.state: Optional[Dict[str, np.ndarray]] = None

    # ------------------------------------------------------------------ setup
    def start(self) -> None:
        """Fit each agent's input normalisers on random feasible steps, then reset the environment."""
        env = self.env
        rng = np.random.default_rng(self.seed + 1)
        s = env.reset(seed=self.seed + 1)
        rows: List[np.ndarray] = []
        for _ in range(self.ppo_cfg.warmup_steps):
            rows.append(s["local"].copy())
            s, _, _, trunc, _ = env.step(env.sample_feasible_action(rng))
            if trunc:
                s = env.reset()
        if rows:
            obs = np.array(rows)                                   # (T, N, D)
            for i in range(self.n):
                x = torch.as_tensor(obs[:, i], dtype=torch.float32)
                self.actors[i].norm.update(x)
                self.critics[i].norm.update(x)
        self.state = env.reset(seed=self.seed)

    # ------------------------------------------------------------------ acting
    def joint_action(self, local_obs: np.ndarray, deterministic: bool = False):
        """Every AMM acts on its own observation row with its own actor."""
        outs = []
        for i in range(self.n):
            o = torch.as_tensor(local_obs[i : i + 1], dtype=torch.float32)
            outs.append(self.actors[i](o, deterministic=deterministic))
        split = torch.cat([o.split for o in outs])
        ap = torch.cat([o.ap for o in outs])
        u = torch.cat([o.u for o in outs])
        raw = self.env.normalized_to_physical(split.numpy(), ap.numpy(), u.detach().numpy().astype(float))
        return outs, raw

    def agent_reward(self, info: Dict[str, Any]) -> np.ndarray:
        r = np.asarray(info["utility"], dtype=float) - self.omega_e * np.asarray(info["energy"], dtype=float)
        return np.full(self.n, r.sum()) if self.reward_mode == "team" else r

    # ------------------------------------------------------------------ one slot
    def step_slot(self) -> None:
        env = self.env
        state = self.state
        with torch.no_grad():
            outs, raw = self.joint_action(state["local"])
            values = [self.critics[i].value(torch.as_tensor(state["local"][i : i + 1],
                                                            dtype=torch.float32)).item()
                      for i in range(self.n)]
        gamma_bar = env.gamma_bar
        action, _ = self.projector.project(raw, gamma_bar)
        nxt, _, terminated, truncated, info = env.step(action)
        rewards = self.agent_reward(info)
        costs = constraint_costs(info, self.url_mode)          # logged only; never used in the reward
        for i in range(self.n):
            o = outs[i]
            self.buffers[i].add(
                glob=state["local"][i], local=state["local"][i : i + 1], split=o.split.numpy(),
                ap=o.ap.numpy(), z=o.z.numpy(), logp=o.log_prob.detach().numpy(),
                executed={k: np.asarray(v)[i : i + 1] for k, v in action.items()},
                reward=float(rewards[i]), costs=costs, value=values[i],
                next_glob=nxt["local"][i], terminated=terminated, truncated=truncated)
        self._slot_log.append({
            "reward": float(np.mean(rewards)), "utility": float(np.mean(info["utility"])),
            "energy": float(np.mean(info["energy"])), "aoi": float(np.mean(info["aoi"])),
            "delivery": float(np.mean(info["delivery_success"])), "iou": float(np.mean(info["iou"])),
            "risk": float(np.mean(info["risk"])), "physical_ok": float(np.mean(info["physical_ok"])),
            **{f"G_{k}": costs[k] for k in CONSTRAINT_KEYS}})
        self.state = env.reset() if (terminated or truncated) else nxt

    # ------------------------------------------------------------------ rollout + update
    def iteration(self, it: int) -> Dict[str, float]:
        self._slot_log = []
        for b in self.buffers:
            b.clear()
        while not self.buffers[0].full:
            self.step_slot()
        stats = []
        for i in range(self.n):                               # each agent learns from its own data only
            self.buffers[i].finish(self.critics[i], self.ppo_cfg.gamma, self.ppo_cfg.gae_lambda)
            stats.append(ppo_update(self.actors[i], self.critics[i], self.buffers[i],
                                    self.opts[i][0], self.opts[i][1], self.ppo_cfg, self.rng))
            self.actors[i].norm.update(torch.as_tensor(self.buffers[i].local.reshape(-1, self.env.obs_dim)))
            self.critics[i].norm.update(torch.as_tensor(self.buffers[i].glob))
        slots = {k: float(np.mean([s[k] for s in self._slot_log])) for k in self._slot_log[0]}
        avg = {k: float(np.mean([s[k] for s in stats])) for k in stats[0]}
        row = {"iteration": it, "env_steps": (it + 1) * self.horizon, **slots, **avg}
        self.history.append(row)
        for b in self.buffers:
            b.clear()
        return row

    def train(self, iterations: Optional[int] = None, out_dir: Optional[str | Path] = None,
              progress: bool = False) -> List[Dict[str, float]]:
        t = self.cfg["training"]
        if iterations is None:                                # same total steps as SAGE-MAPPO
            iterations = int(np.ceil(t["EPISODES"] * t["STEPS_PER_EPISODE"] / self.horizon))
        if iterations < 1:
            raise ValueError("iterations must be >= 1")
        csv = None
        if out_dir is not None:
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            save_config(self.cfg, out_dir / "config.yaml")
            csv = CSVLogger(out_dir / "train_log.csv")
        if self.state is None:
            self.start()
        for it in range(len(self.history), len(self.history) + iterations):
            row = self.iteration(it)
            if csv is not None:
                csv.log(row)
            if progress:
                print(f"it {it:3d} reward {row['reward']:.3f} U {row['utility']:.3f} "
                      f"delivery {row['delivery']:.2f} G_url {row['G_url']:.3f}", flush=True)
        if out_dir is not None:
            self.save(out_dir)
        return self.history

    def save(self, out_dir: str | Path) -> None:
        out_dir = Path(out_dir)
        for i in range(self.n):
            save_model_checkpoint(out_dir / "checkpoint" / f"agent_{i}", self.actors[i], self.critics[i],
                                  self.opts[i][0], self.opts[i][1],
                                  {"agent": i, "iterations": len(self.history), "seed": self.seed})
        save_json({"n_agents": self.n, "iterations": len(self.history)}, out_dir / "checkpoint" / "meta.json")

    # ------------------------------------------------------------------ evaluation interface
    def as_policy(self, deterministic: bool = False) -> "IndependentPPOPolicy":
        return IndependentPPOPolicy(self, deterministic)


class IndependentPPOPolicy:
    """Adapter for :func:`baselines.runner.run_policy` (decentralised execution + projector)."""

    name = "independent_ppo"

    def __init__(self, agent_set: IndependentPPO, deterministic: bool = False) -> None:
        self.a = agent_set
        self.deterministic = deterministic
        self.projector = FeasibilityProjector.from_config(agent_set.env, agent_set.cfg)

    def reset(self, env: SAGESplitEnv) -> None:
        self.projector = FeasibilityProjector.from_config(env, self.a.cfg)
        self._env = env

    def act(self, state, env, queues):
        with torch.no_grad():
            outs, raw = self._joint(env, state["local"])
        action, _ = self.projector.project(raw, env.gamma_bar)
        return action

    def _joint(self, env, local_obs):
        outs = [self.a.actors[i](torch.as_tensor(local_obs[i : i + 1], dtype=torch.float32),
                                 deterministic=self.deterministic) for i in range(self.a.n)]
        split = torch.cat([o.split for o in outs]).numpy()
        ap = torch.cat([o.ap for o in outs]).numpy()
        u = torch.cat([o.u for o in outs]).detach().numpy().astype(float)
        return outs, env.normalized_to_physical(split, ap, u)
