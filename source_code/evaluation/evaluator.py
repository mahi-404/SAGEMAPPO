"""Evaluation of one policy under the common protocol (Phase 11/12).

Queue protocols (both reported, because the SAGE-MAPPO queue setting is an open decision):
  carry : virtual queues persist across episodes (lyapunov.reset_queues_each_episode = false)
  reset : virtual queues are zeroed at the start of every episode
"""
from __future__ import annotations

import copy
from typing import Any, Dict

from baselines.runner import run_policy
from environment.sage_env import SAGESplitEnv
from evaluation.metrics import run_metrics

PROTOCOLS = {"carry": False, "reset": True}


def protocol_cfg(cfg: Dict[str, Any], protocol: str) -> Dict[str, Any]:
    if protocol not in PROTOCOLS:
        raise ValueError(f"protocol must be one of {tuple(PROTOCOLS)}")
    c = copy.deepcopy(cfg)
    c["lyapunov"]["reset_queues_each_episode"] = PROTOCOLS[protocol]
    return c


def scenario_seed(cfg: Dict[str, Any], seed: int) -> int:
    return int(cfg["evaluation"]["eval_seed_offset"]) + int(seed)


def evaluate_policy(cfg: Dict[str, Any], policy, seed: int, protocol: str = "carry",
                    episodes: int | None = None) -> Dict[str, float]:
    """Metrics of ``policy`` on the evaluation scenario of ``seed`` under ``protocol``."""
    c = protocol_cfg(cfg, protocol)
    n = int(c["evaluation"]["episodes"] if episodes is None else episodes)
    env = SAGESplitEnv.from_config(c)
    res = run_policy(c, policy, episodes=n, seed=scenario_seed(c, seed), env=env)
    return run_metrics(res.slots, c)
