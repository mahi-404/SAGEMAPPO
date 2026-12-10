"""Phase 11 common evaluation protocol: every method on the SAME scenarios, mean/std/95% CI over seeds.

Scenario seed = evaluation.eval_seed_offset + seed (disjoint from training streams, identical for all
methods). Learned policies are evaluated in both deterministic and sampled modes and reported separately.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

from baselines.heuristic import RuleBasedHeuristic
from baselines.lyapunov_greedy import LyapunovGreedy
from baselines.random_baseline import RandomFeasible
from baselines.runner import run_policy
from environment.sage_env import SAGESplitEnv
from evaluation.metrics import aggregate_runs, run_metrics
from evaluation.policies import SageMAPPOPolicy, load_independent_ppo
from utils.config import load_config


def make_policies(cfg: Dict[str, Any], env: SAGESplitEnv, sage_dir=None, ippo_dir=None,
                  which=("lyapunov_greedy", "heuristic", "random", "sage_mappo", "independent_ppo")) -> Dict[str, Any]:
    pols: Dict[str, Any] = {}
    for w in which:
        if w == "lyapunov_greedy":
            pols[w] = LyapunovGreedy(env, cfg)
        elif w == "heuristic":
            pols[w] = RuleBasedHeuristic(env, cfg)
        elif w == "random":
            pols[w] = RandomFeasible(env, cfg)
        elif w == "sage_mappo" and sage_dir:
            for mode in ("deterministic", "sampled"):
                pols[f"sage_mappo[{mode}]"] = SageMAPPOPolicy.from_checkpoint(sage_dir, cfg, mode == "deterministic")
        elif w == "independent_ppo" and ippo_dir:
            for mode in ("deterministic", "sampled"):
                pols[f"independent_ppo[{mode}]"] = load_independent_ppo(ippo_dir, cfg, mode == "deterministic")
    return pols


def evaluate(cfg: Dict[str, Any], policies: Dict[str, Any], seeds=None, episodes=None) -> Dict[str, Any]:
    ev = cfg["evaluation"]
    seeds = list(ev["seeds"] if seeds is None else seeds)
    episodes = int(ev["episodes"] if episodes is None else episodes)
    out: Dict[str, Any] = {"seeds": seeds, "episodes": episodes, "methods": {}}
    for name, pol in policies.items():
        runs: List[Dict[str, float]] = []
        for s in seeds:
            env = SAGESplitEnv.from_config(cfg)
            res = run_policy(cfg, pol, episodes=episodes, seed=int(ev["eval_seed_offset"]) + int(s), env=env)
            runs.append(run_metrics(res.slots, cfg))
        out["methods"][name] = {"per_seed": runs, "stats": aggregate_runs(runs)}
    return out


def table(result: Dict[str, Any], cols=("mission_utility", "reward_lyapunov", "energy_j", "aoi_s", "delivery_success",
                                        "viol_urllc", "viol_tracking", "viol_semantic", "viol_risk",
                                        "constraint_satisfaction", "mec_utilization", "queue_growth_rate")) -> str:
    lines = ["method".ljust(28) + "".join(c[:14].rjust(15) for c in cols)]
    for m, d in result["methods"].items():
        row = m.ljust(28)
        for c in cols:
            s = d["stats"][c]
            row += (f"{s['mean']:.3g}" + ("" if s["n"] == 1 else f"±{s['ci_half']:.2g}")).rjust(15)
        lines.append(row)
    return "\n".join(lines)


def main() -> None:  # pragma: no cover - thin CLI
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--sage-dir")
    ap.add_argument("--ippo-dir")
    ap.add_argument("--episodes", type=int)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--out", default="results/evaluation/default")
    a = ap.parse_args()
    cfg = load_config(a.config)
    env = SAGESplitEnv.from_config(cfg)
    pols = make_policies(cfg, env, a.sage_dir, a.ippo_dir)
    t0 = time.time()
    res = evaluate(cfg, pols, a.seeds, a.episodes)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "evaluation.json").write_text(json.dumps(res, indent=1))
    (out / "table.txt").write_text(table(res))
    print(table(res)); print(f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
