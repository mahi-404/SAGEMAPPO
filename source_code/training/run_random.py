"""Run the optional random-feasible baseline: `python -m training.run_random`."""

from __future__ import annotations

import argparse
import time

from baselines.random_baseline import RandomFeasible
from baselines.runner import run_policy, save_run
from environment.sage_env import SAGESplitEnv
from utils.config import load_config
from utils.seed import set_seed


def main() -> None:  # pragma: no cover - thin CLI
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/random/default/42")
    a = ap.parse_args()
    cfg = load_config(a.config)
    set_seed(a.seed)
    env = SAGESplitEnv.from_config(cfg)
    t0 = time.time()
    res = run_policy(cfg, RandomFeasible(env, cfg, seed=a.seed), episodes=a.episodes, seed=a.seed, env=env)
    print(save_run(res, a.out, cfg, seed=a.seed, seconds=time.time() - t0))


if __name__ == "__main__":  # pragma: no cover
    main()
