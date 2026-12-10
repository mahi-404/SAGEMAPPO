"""SAGE-MAPPO training loop (spec Phase 6; paper Algorithm 2).

Order of operations per slot (spec Sec. 11 -- this ordering must be preserved):

    observe -> sample hybrid action -> joint raw action -> feasibility projection -> execute
    -> observe results (AoI is updated by the environment, Eq. (15))
    -> Lyapunov reward r_L (uses Q(t)) -> SAGE reward r = r_L - sum_k lambda_k G_k
    -> store transition -> update energy queue -> update AoI queue
    -> [buffer holds H transitions] GAE -> returns -> K PPO epochs (actor, critic)
       -> average constraint violations -> dual update (Eq. (35)) -> clear buffer

``trace`` (optional list) receives the event names in execution order so tests can verify this.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from algorithms.buffer import RolloutBuffer
from algorithms.feasibility import FeasibilityProjector
from algorithms.lyapunov import (VirtualQueues, lyapunov_function, lyapunov_reward, reward_kwargs,
                                 update_aoi_queue, update_energy_queue)
from algorithms.ppo import PPOConfig, make_optimizers, ppo_update
from algorithms.primal_dual import (CONSTRAINT_KEYS, DualVariables, constraint_costs,
                                    sage_reward, url_mode_from_config)
from environment.sage_env import SAGESplitEnv
from models.actor import HybridActor, to_env_action
from models.critic import CentralizedCritic
from training.train_ppo import warmup_normalizers
from utils.checkpoint import save_json, save_model_checkpoint
from utils.config import load_config, save_config
from utils.logger import CSVLogger
from utils.seed import set_seed


class SageMAPPO:
    """Holds every component of one SAGE-MAPPO run and exposes the loop of Algorithm 2."""

    def __init__(self, cfg: Dict[str, Any], seed: Optional[int] = None,
                 trace: Optional[List[str]] = None) -> None:
        self.cfg = cfg
        self.seed = int(cfg["experiment"]["seed"] if seed is None else seed)
        self.trace = trace
        set_seed(self.seed)
        self.ppo_cfg = PPOConfig.from_config(cfg)
        # Initialize actor theta, centralised critic phi, dual variables, energy/AoI queues
        self.env = SAGESplitEnv.from_config(cfg)
        self.actor = HybridActor.from_config(cfg, self.env.obs_dim)
        self.critic = CentralizedCritic.from_config(cfg, self.env.global_dim)
        self.duals = DualVariables.from_config(cfg)
        if not bool(cfg.get("ablation", {}).get("primal_dual", True)):
            self.duals.values = {k: 0.0 for k in self.duals.values}
            self.duals._init = dict(self.duals.values)
        self.queues = VirtualQueues.from_env(self.env)
        self.projector = FeasibilityProjector.from_config(self.env, cfg)
        self.opt_actor, self.opt_critic = make_optimizers(self.actor, self.critic, self.ppo_cfg)
        self.horizon = int(cfg["training"]["ROLLOUT_HORIZON"])
        self.buffer = RolloutBuffer(self.horizon, self.env.p.n_amm, self.env.p.n_ap,
                                    self.env.obs_dim, self.env.global_dim)
        self.url_mode = url_mode_from_config(cfg)
        self.reward_kw = reward_kwargs(cfg)
        ab = cfg.get("ablation", {})
        self.use_queues = bool(ab.get("lyapunov_queues", True))
        self.use_duals = bool(ab.get("primal_dual", True))
        self.use_projection = bool(ab.get("projection", True))
        self.reset_queues_each_episode = bool(cfg["lyapunov"].get("reset_queues_each_episode", False))
        self.rng = np.random.default_rng(self.seed)
        self.history: List[Dict[str, float]] = []
        self._slot_log: List[Dict[str, float]] = []
        self._ep_acc = 0.0
        self._ep_returns: List[float] = []
        self.state: Optional[Dict[str, np.ndarray]] = None

    # ------------------------------------------------------------------ helpers
    def _t(self, name: str) -> None:
        if self.trace is not None:
            self.trace.append(name)

    def _observe(self) -> Dict[str, np.ndarray]:
        """State including the current virtual queues Q(t)."""
        self.env.set_virtual_queues(self.queues.q_energy, self.queues.q_aoi)
        return self.env.observe()

    def start(self) -> None:
        warmup_normalizers(self.env, self.actor, self.critic, self.ppo_cfg.warmup_steps, self.seed + 1)
        self.env.reset(seed=self.seed)
        self.state = self._observe()

    # ------------------------------------------------------------------ one slot
    def step_slot(self) -> None:
        env, buf = self.env, self.buffer
        state = self.state
        # observe local state; sample split, AP scores, continuous action -> joint raw action
        self._t("observe")
        g = torch.as_tensor(state["global"], dtype=torch.float32)[None]
        o = torch.as_tensor(state["local"], dtype=torch.float32)
        with torch.no_grad():
            out = self.actor(o)                       # each AMM acts on its own row only
            value = self.critic.value(g).item()
        self._t("sample_action")
        raw = to_env_action(env, out)
        self._t("joint_raw_action")
        gamma_bar = env.gamma_bar
        action = self.projector.project(raw, gamma_bar)[0] if self.use_projection else raw
        self._t("feasibility_projection")
        nxt, _, terminated, truncated, info = env.step(action)   # AoI updated inside (Eq. (15))
        self._t("execute")
        # Lyapunov reward with Q(t), then the constrained SAGE reward
        r_l, parts = lyapunov_reward(utility=info["utility"], energy_j=info["energy"],
                                     q_energy=self.queues.q_energy, q_aoi=self.queues.q_aoi,
                                     aoi_s=info["aoi"], **self.reward_kw)
        self._t("lyapunov_reward")
        costs = constraint_costs(info, self.url_mode)
        r_sage, penalties = sage_reward(r_l, self.duals, costs)
        self._t("sage_reward")
        buf.add(glob=state["global"], local=state["local"], split=out.split.numpy(),
                ap=out.ap.numpy(), z=out.z.numpy(), logp=out.log_prob.numpy(), executed=action,
                reward=r_sage, costs=costs, value=value, next_glob=nxt["global"],
                terminated=terminated, truncated=truncated)
        self._t("store_transition")
        # virtual queues advance to Q(t+1) only AFTER the reward and the store
        if self.use_queues:
            self.queues.q_energy = update_energy_queue(self.queues.q_energy, info["energy"],
                                                       self.queues.energy_budget_j)
        self._t("update_energy_queue")
        if self.use_queues:
            self.queues.q_aoi = update_aoi_queue(self.queues.q_aoi, info["aoi"], self.queues.aoi_max_s)
        self._t("update_aoi_queue")
        self._slot_log.append({
            "r_lyapunov": r_l, "r_sage": r_sage, "utility": float(np.mean(info["utility"])),
            "energy": float(np.mean(info["energy"])), "aoi": float(np.mean(info["aoi"])),
            "delivery": float(np.mean(info["delivery_success"])),
            "physical_ok": float(np.mean(info["physical_ok"])),
            "iou": float(np.mean(info["iou"])), "risk": float(np.mean(info["risk"])),
            "penalty": float(sum(penalties.values())),
            "q_energy": float(np.mean(self.queues.q_energy)), "q_aoi": float(np.mean(self.queues.q_aoi)),
            "lyapunov": lyapunov_function(self.queues.q_energy, self.queues.q_aoi),
        })
        self._ep_acc += r_sage
        if terminated or truncated:
            self._ep_returns.append(self._ep_acc); self._ep_acc = 0.0
        # the bootstrap state x_{t+1} must contain Q(t+1)
        buf.update_last_next_glob(self._observe()["global"])
        if terminated or truncated:
            self._t("reset_environment")
            env.reset()
            if self.reset_queues_each_episode:
                self.queues.reset()
        self.state = self._observe()

    # ------------------------------------------------------------------ one rollout + update
    def iteration(self, it: int) -> Dict[str, float]:
        self._slot_log, self._ep_returns = [], []
        lam_used = dict(self.duals.values)
        self.buffer.clear()
        while not self.buffer.full:
            self.step_slot()
        self._t("gae_returns")
        self.buffer.finish(self.critic, self.ppo_cfg.gamma, self.ppo_cfg.gae_lambda)
        self._t("ppo_update")
        stats = ppo_update(self.actor, self.critic, self.buffer, self.opt_actor, self.opt_critic,
                           self.ppo_cfg, self.rng)
        # refresh the input normalisers only after the update (keeps old log-probs valid inside it)
        self.actor.norm.update(torch.as_tensor(self.buffer.local.reshape(-1, self.env.obs_dim)))
        self.critic.norm.update(torch.as_tensor(self.buffer.glob))
        self._t("average_constraint_violations")
        g_hat = self.buffer.mean_costs()
        self._t("update_dual_variables")
        if self.use_duals:
            self.duals.update(g_hat)
        self._t("clear_buffer")
        slots = {k: float(np.mean([s[k] for s in self._slot_log])) for k in self._slot_log[0]}
        row: Dict[str, float] = {
            "iteration": it, "env_steps": (it + 1) * self.horizon, **slots,
            "episode_return": float(np.mean(self._ep_returns)) if self._ep_returns else float("nan"),
            **{f"G_{k}": g_hat[k] for k in CONSTRAINT_KEYS},
            **{f"lambda_{k}": self.duals.values[k] for k in CONSTRAINT_KEYS},
            **{f"lambda_used_{k}": lam_used[k] for k in CONSTRAINT_KEYS}, **stats,
        }
        self.history.append(row)
        self.buffer.clear()
        return row

    # ------------------------------------------------------------------ full run
    def train(self, iterations: Optional[int] = None, out_dir: Optional[str | Path] = None,
              progress: bool = False) -> List[Dict[str, float]]:
        t = self.cfg["training"]
        if iterations is None:     # EPISODES x STEPS_PER_EPISODE environment steps in total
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
                print(f"it {it:3d} r_L {row['r_lyapunov']:9.2f} U {row['utility']:.3f} "
                      f"G_url {row['G_url']:.3f} lam_url {row['lambda_url']:.3f}", flush=True)
        if out_dir is not None:
            self.save(out_dir)
        return self.history

    def save(self, out_dir: str | Path) -> None:
        out_dir = Path(out_dir)
        self.duals.save(out_dir / "dual_variables.json")
        save_model_checkpoint(out_dir / "checkpoint", self.actor, self.critic, self.opt_actor,
                              self.opt_critic, {"iterations": len(self.history), "seed": self.seed,
                                                "duals": self.duals.values,
                                                "q_energy": self.queues.q_energy.tolist(),
                                                "q_aoi": self.queues.q_aoi.tolist()})


def main() -> None:  # pragma: no cover - thin CLI
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--iterations", type=int, default=None)
    ap.add_argument("--out", default="results/sage_mappo/default/42")
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    run = SageMAPPO(load_config(a.config), seed=a.seed)
    run.train(a.iterations, a.out, progress=True)


if __name__ == "__main__":  # pragma: no cover
    main()
