import numpy as np
import pytest
from scipy import stats

from baselines.heuristic import RuleBasedHeuristic
from baselines.random_baseline import RandomFeasible
from baselines.runner import run_policy
from environment.sage_env import SAGESplitEnv
from evaluation.metrics import aggregate, aggregate_runs, queue_stability, run_metrics
from evaluation.policies import SageMAPPOPolicy
from training.evaluate_all import evaluate, table
from utils.config import load_config


@pytest.fixture(scope="module")
def cfg():
    return load_config("config/config.yaml", overrides={"training": {"STEPS_PER_EPISODE": 8}})


def test_aggregate_matches_scipy():
    v = [1.0, 2.0, 4.0, 7.0]
    a = aggregate(v)
    lo, hi = stats.t.interval(0.95, 3, loc=np.mean(v), scale=stats.sem(v))
    assert a["mean"] == pytest.approx(3.5) and a["std"] == pytest.approx(np.std(v, ddof=1))
    assert a["ci_low"] == pytest.approx(lo) and a["ci_high"] == pytest.approx(hi) and a["n"] == 4


def test_aggregate_single_seed_is_undefined_not_zero():
    a = aggregate([2.0])
    assert a["mean"] == 2.0 and np.isnan(a["std"]) and np.isnan(a["ci_half"])


def test_aggregate_identical_values_zero_width():
    a = aggregate([3.0, 3.0, 3.0])
    assert a["std"] == 0 and a["ci_half"] == 0


def test_aggregate_empty_raises():
    with pytest.raises(ValueError):
        aggregate([])


def test_queue_stability_rates():
    slots = [{"episode": 0, "q_energy": float(t), "q_aoi": 0.0} for t in range(5)]   # grows 1/slot
    r = queue_stability(slots, 1, 0.05)
    assert r["queue_growth_rate"] == pytest.approx(1.0) and r["queue_stable"] == 0.0 and r["queue_max"] == 4
    flat = [{"episode": 0, "q_energy": 2.0, "q_aoi": 0.0}] * 5
    assert queue_stability(flat, 1, 0.05)["queue_stable"] == 1.0
    two = [{"episode": e, "q_energy": float(t), "q_aoi": 0.0} for e in (0, 1) for t in range(3)]
    assert queue_stability(two, 2, 0.05)["queue_growth_rate"] == pytest.approx(1.0)   # per-episode, not across


def test_run_metrics_values_and_ranges(cfg):
    env = SAGESplitEnv.from_config(cfg)
    res = run_policy(cfg, RuleBasedHeuristic(env, cfg), episodes=2, seed=3, env=env)
    m = run_metrics(res.slots, cfg)
    assert m["mission_utility"] == pytest.approx(np.mean([s["utility"] for s in res.slots]))
    for k in ("viol_urllc", "viol_tracking", "viol_semantic", "viol_risk", "constraint_satisfaction",
              "mec_utilization", "bandwidth_utilization", "ap_utilization", "delivery_success"):
        assert 0.0 <= m[k] <= 1.0 + 1e-9
    assert set(m) >= {"energy_j", "aoi_s", "queue_stable", "reward_lyapunov"}


def test_violation_indicator_matches_env_arrays(cfg):
    env = SAGESplitEnv.from_config(cfg)
    res = run_policy(cfg, RandomFeasible(env, cfg), episodes=1, seed=5, env=env)
    assert any(s["viol_url"] > 0 or s["viol_trk"] > 0 or s["viol_sem"] > 0 for s in res.slots)  # random violates
    # satisfied flag is consistent: sat_all == 1 only if every per-constraint flag is 1
    for s in res.slots:
        assert s["sat_all"] == float(all(s[f"sat_{k}"] for k in ("url", "trk", "sem", "risk")))


def test_common_scenarios_across_methods(cfg):
    """Channel realisations after a run are identical for different policies (env stream is policy-independent)."""
    gains = []
    for mk in (RuleBasedHeuristic, RandomFeasible):
        env = SAGESplitEnv.from_config(cfg)
        run_policy(cfg, mk(env, cfg), episodes=1, seed=10042, env=env)
        gains.append(env.observe()["local"][:, :env.p.n_ap].copy())
    np.testing.assert_array_equal(gains[0], gains[1])


def test_evaluate_structure_and_determinism(cfg):
    mk = lambda: {"heuristic": RuleBasedHeuristic(SAGESplitEnv.from_config(cfg), cfg)}
    r1 = evaluate(cfg, mk(), seeds=[1, 2], episodes=1)
    r2 = evaluate(cfg, mk(), seeds=[1, 2], episodes=1)
    d = r1["methods"]["heuristic"]
    assert len(d["per_seed"]) == 2 and d["stats"]["mission_utility"]["n"] == 2
    assert d["per_seed"][0]["mission_utility"] != d["per_seed"][1]["mission_utility"]    # seeds differ
    assert r1["methods"]["heuristic"]["per_seed"] == r2["methods"]["heuristic"]["per_seed"]
    assert "heuristic" in table(r1)


def test_eval_seed_disjoint_from_training(cfg):
    assert cfg["evaluation"]["eval_seed_offset"] > max(cfg["evaluation"]["seeds"]) + 1000


def test_checkpoint_policy_roundtrip(cfg, tmp_path):
    from training.train_sage_mappo import SageMAPPO
    t = SageMAPPO(cfg); t.start(); t.save(tmp_path)
    pol = SageMAPPOPolicy.from_checkpoint(tmp_path, cfg, True)
    env = SAGESplitEnv.from_config(cfg)
    r = run_policy(cfg, pol, episodes=1, seed=7, env=env)
    r2 = run_policy(cfg, SageMAPPOPolicy.from_checkpoint(tmp_path, cfg, True), episodes=1, seed=7)
    assert r.summary() == r2.summary()                         # deterministic + loaded weights reproduce
    t.actor.eval()
    for p_a, p_b in zip(t.actor.parameters(), pol.actor.parameters()):
        assert torch_equal(p_a, p_b)


def torch_equal(a, b):
    import torch
    return torch.equal(a, b)
