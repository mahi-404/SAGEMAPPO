"""Phase-5 MAPPO trainer (plain PPO machinery on the SAGE-Split env).

The reward here is the environment's Phase-1 diagnostic reward (sum_i U_i - omega_E E_i). The
Lyapunov reward, constrained reward and dual updates are added in Phase 6; ``reward_fn`` is the
plug-in point. Every action goes through the Phase-3 feasibility projector before execution.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch

from algorithms.buffer import RolloutBuffer
from algorithms.feasibility import FeasibilityProjector
from algorithms.ppo import PPOConfig, make_optimizers, ppo_update
from algorithms.primal_dual import constraint_costs, url_mode_from_config
from environment.sage_env import SAGESplitEnv
from models.actor import HybridActor, to_env_action
from models.critic import CentralizedCritic
from utils.checkpoint import save_model_checkpoint
from utils.config import load_config
from utils.logger import CSVLogger
from utils.seed import set_seed

RewardFn = Callable[[float, Dict[str, Any]], float]


def warmup_normalizers(env: SAGESplitEnv, actor, critic, steps: int, seed: int) -> None:
    """Fit the input normalisers on random feasible steps (no learning)."""
    if steps <= 0:
        return
    rng = np.random.default_rng(seed)
    s = env.reset(seed=seed)
    loc, glo = [], []
    for _ in range(steps):
        loc.append(s["local"]); glo.append(s["global"])
        s, _, _, trunc, _ = env.step(env.sample_feasible_action(rng))
        if trunc:
            s = env.reset()
    actor.norm.update(torch.as_tensor(np.concatenate(loc), dtype=torch.float32))
    critic.norm.update(torch.as_tensor(np.array(glo), dtype=torch.float32))


def collect_rollout(env, actor, critic, projector, buffer: RolloutBuffer, state,
                    url_mode: str, reward_fn: Optional[RewardFn] = None):
    """Fill ``buffer`` with ``capacity`` slots; returns (state, finished-episode returns)."""
    ep_returns: List[float] = []
    ep_acc = getattr(env, "_ep_return_acc", 0.0)
    while not buffer.full:
        g = torch.as_tensor(state["global"], dtype=torch.float32)[None]
        o = torch.as_tensor(state["local"], dtype=torch.float32)
        with torch.no_grad():
            out = actor(o)                       # decentralised: each AMM uses only its own row
            value = critic.value(g).item()
        raw = to_env_action(env, out)
        gamma_bar = env.gamma_bar
        action, _ = projector.project(raw, gamma_bar)
        nxt, reward, terminated, truncated, info = env.step(action)
        if reward_fn is not None:
            reward = reward_fn(reward, info)
        buffer.add(glob=state["global"], local=state["local"], split=out.split.numpy(),
                   ap=out.ap.numpy(), z=out.z.numpy(), logp=out.log_prob.numpy(),
                   executed=action, reward=reward, costs=constraint_costs(info, url_mode),
                   value=value, next_glob=nxt["global"], terminated=terminated,
                   truncated=truncated)
        ep_acc += reward
        state = nxt
        if terminated or truncated:
            ep_returns.append(ep_acc); ep_acc = 0.0
            state = env.reset()
    env._ep_return_acc = ep_acc
    return state, ep_returns


def train(cfg: Dict[str, Any], iterations: int, *, out_dir: Optional[str | Path] = None,
          reward_fn: Optional[RewardFn] = None, seed: Optional[int] = None) -> Dict[str, Any]:
    seed = int(cfg["experiment"]["seed"] if seed is None else seed)
    set_seed(seed)
    ppo_cfg = PPOConfig.from_config(cfg)
    env = SAGESplitEnv.from_config(cfg)
    actor = HybridActor.from_config(cfg, env.obs_dim)
    critic = CentralizedCritic.from_config(cfg, env.global_dim)
    projector = FeasibilityProjector.from_config(env, cfg)
    opt_a, opt_c = make_optimizers(actor, critic, ppo_cfg)
    H = int(cfg["training"]["ROLLOUT_HORIZON"])
    buf = RolloutBuffer(H, env.p.n_amm, env.p.n_ap, env.obs_dim, env.global_dim)
    url_mode = url_mode_from_config(cfg)
    rng = np.random.default_rng(seed)
    warmup_normalizers(env, actor, critic, ppo_cfg.warmup_steps, seed + 1)
    state = env.reset(seed=seed)
    env._ep_return_acc = 0.0
    csv = None
    if out_dir is not None:
        out_dir = Path(out_dir)
        csv = CSVLogger(out_dir / "train_log.csv")
    history: List[Dict[str, float]] = []
    initial = {k: v.clone() for k, v in actor.state_dict().items()}
    for it in range(iterations):
        buf.clear()
        state, ep_ret = collect_rollout(env, actor, critic, projector, buf, state, url_mode, reward_fn)
        buf.finish(critic, ppo_cfg.gamma, ppo_cfg.gae_lambda)
        stats = ppo_update(actor, critic, buf, opt_a, opt_c, ppo_cfg, rng)
        # refresh the normalisers AFTER the update so old log-probs stay consistent within it
        actor.norm.update(torch.as_tensor(buf.local.reshape(-1, env.obs_dim)))
        critic.norm.update(torch.as_tensor(buf.glob))
        row = {"iteration": it, "mean_reward": float(buf.reward.mean()),
               "mean_episode_return": float(np.mean(ep_ret)) if ep_ret else float("nan"),
               **{f"G_{k}": v for k, v in buf.mean_costs().items()}, **stats}
        history.append(row)
        if csv is not None:
            csv.log(row)
    if out_dir is not None:
        save_model_checkpoint(out_dir / "checkpoint", actor, critic, opt_a, opt_c,
                              {"iterations": iterations, "seed": seed})
    return {"actor": actor, "critic": critic, "history": history, "initial_actor": initial,
            "optimizers": (opt_a, opt_c), "env": env}


def main() -> None:  # pragma: no cover - thin CLI
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--iterations", type=int, default=5)
    ap.add_argument("--out", default="results/ppo_gate")
    a = ap.parse_args()
    res = train(load_config(a.config), a.iterations, out_dir=a.out)
    print(res["history"][-1])


if __name__ == "__main__":  # pragma: no cover
    main()
