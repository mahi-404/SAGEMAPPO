"""Shared evaluation loop for non-learning and learned baselines (Phases 7-10).

Every policy is run through the SAME slot loop as SAGE-MAPPO's training loop: the Lyapunov
queues are advanced with Eqs. (19)-(20), the reported Lyapunov reward is Eq. (23) with Q(t),
and the safety costs are the Eq. (29)-(32) aggregates, so numbers are directly comparable.
A policy only has to provide ``reset(env)`` and ``act(state, env, queues) -> action``;
it may also define ``update(info)``, called with the slot's results after every step.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol

import numpy as np

from algorithms.lyapunov import (VirtualQueues, lyapunov_function, lyapunov_reward, reward_kwargs,
                                 update_aoi_queue, update_energy_queue)
from algorithms.primal_dual import CONSTRAINT_KEYS, constraint_costs, url_mode_from_config
from environment.sage_env import SAGESplitEnv


class Policy(Protocol):
    name: str

    def reset(self, env: SAGESplitEnv) -> None: ...

    def act(self, state: Dict[str, np.ndarray], env: SAGESplitEnv,
            queues: VirtualQueues) -> Dict[str, np.ndarray]: ...


@dataclass
class RunResult:
    name: str
    slots: List[Dict[str, float]] = field(default_factory=list)
    episodes: List[Dict[str, float]] = field(default_factory=list)

    def mean(self, key: str) -> float:
        return float(np.mean([s[key] for s in self.slots]))

    def summary(self) -> Dict[str, float]:
        keys = [k for k in self.slots[0] if k not in ("episode", "t")]
        return {k: self.mean(k) for k in keys}


def save_run(res: "RunResult", out_dir: Any, cfg: Dict[str, Any], *, seed: int, seconds: float) -> Dict[str, float]:
    """Write ``slots.csv``, ``summary.json`` and ``config.yaml``; returns the summary."""
    from pathlib import Path

    import pandas as pd

    from utils.checkpoint import save_json
    from utils.config import save_config

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(res.slots).to_csv(out / "slots.csv", index=False)
    summary = {**res.summary(), "episodes": len(res.episodes), "seed": seed,
               "sec_per_slot": seconds / max(1, len(res.slots))}
    save_json(summary, out / "summary.json")
    save_config(cfg, out / "config.yaml")
    return summary


RESOURCE_KEYS = ("mec_capacity", "radio_power", "radio_bw_ul", "radio_bw_dl", "association", "no_ap_offload",
                 "fronthaul", "domain")


def resource_violated(v, tol: float = 1e-6) -> bool:
    """True if the EXECUTED action breaks any coupled capacity / association / domain constraint."""
    return any(bool(np.any(np.asarray(v[k], dtype=float) > tol)) for k in RESOURCE_KEYS)


def run_policy(cfg: Dict[str, Any], policy: Policy, *, episodes: int, seed: int,
               env: Optional[SAGESplitEnv] = None) -> RunResult:
    """Run ``episodes`` episodes of ``policy``; per-slot metrics are returned in ``slots``."""
    if episodes < 1:
        raise ValueError("episodes must be >= 1")
    env = env or SAGESplitEnv.from_config(cfg)
    queues = VirtualQueues.from_env(env)
    kw, url_mode = reward_kwargs(cfg), url_mode_from_config(cfg)
    tol = {k: float(cfg["primal_dual"]["tolerance"][k]) for k in CONSTRAINT_KEYS}
    vtol = float(cfg["evaluation"]["violation_tol"])
    reset_q = bool(cfg["lyapunov"].get("reset_queues_each_episode", False))
    res = RunResult(getattr(policy, "name", type(policy).__name__))
    env.reset(seed=seed)
    policy.reset(env)
    for ep in range(episodes):
        if ep > 0:
            env.reset()
            if reset_q:
                queues.reset()
        env.set_virtual_queues(queues.q_energy, queues.q_aoi)
        state = env.observe()
        start = len(res.slots)
        done = False
        while not done:
            action = policy.act(state, env, queues)
            nxt, _, terminated, truncated, info = env.step(action)
            if hasattr(policy, "update"):          # optional feedback hook (rule-based controllers)
                policy.update(info)
            r_l, _ = lyapunov_reward(utility=info["utility"], energy_j=info["energy"],
                                     q_energy=queues.q_energy, q_aoi=queues.q_aoi,
                                     aoi_s=info["aoi"], **kw)
            costs = constraint_costs(info, url_mode)
            v, crit = info["violations"], np.asarray(info["critical"], dtype=bool)
            n_crit, n_off = max(int(crit.sum()), 1), max(int(np.sum(info["action"]["split"] < env.p.n_layers)), 1)
            u = info["utilization"]
            queues.q_energy = update_energy_queue(queues.q_energy, info["energy"], queues.energy_budget_j)
            queues.q_aoi = update_aoi_queue(queues.q_aoi, info["aoi"], queues.aoi_max_s)
            res.slots.append({
                "episode": ep, "t": info["t"], "r_lyapunov": r_l,
                "utility": float(np.mean(info["utility"])), "energy": float(np.mean(info["energy"])),
                "aoi": float(np.mean(info["aoi"])), "delivery": float(np.mean(info["delivery_success"])),
                "iou": float(np.mean(info["iou"])), "risk": float(np.mean(info["risk"])),
                "physical_ok": float(np.mean(info["physical_ok"])),
                "latency": float(np.mean(info["latency"])),
                **{f"G_{k}": costs[k] for k in CONSTRAINT_KEYS},
                "q_energy": float(np.mean(queues.q_energy)), "q_aoi": float(np.mean(queues.q_aoi)),
                "lyapunov": lyapunov_function(queues.q_energy, queues.q_aoi),
                "offload_frac": float(np.mean(info["action"]["split"] < env.p.n_layers)),
                "reward_diagnostic": float(info["diagnostic_reward"]),
                # violation indicators: C1 per AMM, C2-C4 per critical object (Eqs. (24)-(28))
                "viol_url": float(np.mean(np.asarray(v["url"]) > vtol)),
                "viol_trk": float(np.sum(np.asarray(v["trk"]) > vtol) / n_crit),
                "viol_sem": float(np.sum(np.asarray(v["sem"]) > vtol) / n_crit),
                "viol_risk": float(np.sum(np.asarray(v["risk"]) > vtol) / n_crit),
                "sat_all": float(all(costs[k] <= tol[k] for k in CONSTRAINT_KEYS)),
                **{f"sat_{k}": float(costs[k] <= tol[k]) for k in CONSTRAINT_KEYS},
                "util_mec": float(u["mec"]), "util_bw": float(u["bandwidth_ul"]),
                "util_ap": float(np.mean(u["ap"])), "util_ap_max": float(np.max(u["ap"])),
                "viol_resource": float(resource_violated(v)),
                "mec_unstable": float(info["numerical_flags"]["queue_unstable"] / n_off),
            })
            env.set_virtual_queues(queues.q_energy, queues.q_aoi)
            state = env.observe()
            done = terminated or truncated
        seg = res.slots[start:]
        res.episodes.append({k: float(np.mean([s[k] for s in seg])) for k in seg[0]
                             if k not in ("episode", "t")})
    return res
