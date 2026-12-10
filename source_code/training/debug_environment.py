"""Phase-1 gate: run random feasible steps, check for NaN/Inf, save a diagnostic rollout.

Usage (from the repository root)::

    python training/debug_environment.py [--steps 100] [--seed 42] [--out results/debug_rollout.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from environment.sage_env import SAGESplitEnv  # noqa: E402
from utils.config import load_config, save_config  # noqa: E402
from utils.logger import get_logger  # noqa: E402
from utils.seed import set_seed  # noqa: E402


def to_serializable(obj: Any) -> Any:
    """Recursively convert numpy types to JSON-compatible Python types."""
    if isinstance(obj, dict):
        return {str(k): to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_serializable(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def summarize_step(info: dict, reward: float) -> dict:
    v = info["violations"]
    return {
        "t": info["t"],
        "reward": reward,
        "utility": info["utility"],
        "energy": info["energy"],
        "latency": info["latency"],
        "aoi": info["aoi"],
        "aoi_next": info["aoi_next"],
        "delivery_success": info["delivery_success"],
        "split": info["action"]["split"],
        "G": info["G"],
        "violation_totals": {
            k: float(np.sum(val)) for k, val in v.items()
            if k not in ("aggregates", "physical_ok", "fronthaul_load")
        },
        "physical_ok": info["physical_ok"],
        "utilization": {
            "mec": info["utilization"]["mec"],
            "bandwidth_ul": info["utilization"]["bandwidth_ul"],
            "ap": info["utilization"]["ap"],
        },
        "numerical_flags": info["numerical_flags"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--out", type=str, default=str(ROOT / "results" / "debug_rollout.json"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = cfg["experiment"]["seed"] if args.seed is None else args.seed
    log = get_logger("debug_env", cfg["logging"]["level"])
    set_seed(seed)

    env = SAGESplitEnv.from_config(cfg)
    env.reset(seed=seed)
    records, first_detail = [], None
    n_steps = args.steps
    while len(records) < n_steps:
        if len(records) and len(records) % env.p.steps_per_episode == 0:
            env.reset(seed=seed + len(records))
        _, reward, _, _, info = env.step(env.sample_feasible_action())
        if not np.isfinite(reward):
            raise FloatingPointError(f"non-finite reward at step {len(records)}")
        if first_detail is None:
            first_detail = info
        records.append(summarize_step(info, reward))

    out = {
        "algorithm": "random_feasible_sampler (no learning)",
        "seed": seed,
        "config_id": cfg["experiment"]["config_id"],
        "N": env.p.n_amm, "M": env.p.n_ap, "L": env.p.n_layers,
        "steps": len(records),
        "all_finite": True,
        "note": "Phase-1 diagnostic rollout. Reward = sum_i(U_i - omega_E * E_i). "
                "All environment numbers are simulation parameters, not paper values.",
        "mean_reward": float(np.mean([r["reward"] for r in records])),
        "fraction_physical_ok": float(np.mean([r["physical_ok"] for r in records])),
        "first_step_full_info": first_detail,
        "rollout": records,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(to_serializable(out), fh, indent=1, allow_nan=False)  # allow_nan=False: fail on NaN/Inf
    save_config(cfg, path.with_name("debug_rollout_config.yaml"))
    log.info("saved %d-step rollout to %s (mean reward %.3f)", len(records), path, out["mean_reward"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
