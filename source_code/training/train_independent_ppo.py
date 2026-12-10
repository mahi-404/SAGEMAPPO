"""Train the Independent PPO baseline (spec Phase 8): ``python -m training.train_independent_ppo``."""

from __future__ import annotations

import argparse

from baselines.independent_ppo import IndependentPPO
from utils.config import load_config


def main() -> None:  # pragma: no cover - thin CLI
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--iterations", type=int, default=None)
    ap.add_argument("--out", default="results/independent_ppo/default/42")
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    run = IndependentPPO(load_config(a.config), seed=a.seed)
    run.train(a.iterations, a.out, progress=True)


if __name__ == "__main__":  # pragma: no cover
    main()
