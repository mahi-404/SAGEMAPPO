"""Phase 10 tests: random actions through the feasibility projector (sanity-check baseline)."""

import copy

import numpy as np
import pytest

from baselines.random_baseline import RandomFeasible
from baselines.runner import run_policy
from environment.sage_env import ACTION_KEYS, SAGESplitEnv
from utils.config import load_config

CFG = "config/config.yaml"


@pytest.fixture()
def cfg():
    return load_config(CFG, overrides={"system": {"N_AMM": 3, "M_AP": 3}, "training": {"STEPS_PER_EPISODE": 8}})


@pytest.fixture()
def env(cfg):
    e = SAGESplitEnv.from_config(cfg)
    e.reset(seed=1)
    return e


def test_raw_actions_are_random_and_generally_infeasible(env, cfg):
    pol = RandomFeasible(env, cfg)
    gamma = env.gamma_bar
    infeasible = sum(not pol.projector.is_feasible(pol.raw_action(), gamma) for _ in range(50))
    assert infeasible > 40                                     # the projector has real work to do
    a, b = pol.raw_action(), pol.raw_action()
    assert not np.array_equal(a["c"], b["c"])
    assert set(a) == set(ACTION_KEYS)


def test_every_executed_action_is_feasible(env, cfg):
    pol = RandomFeasible(env, cfg)
    for _ in range(60):
        a = pol.act(env.observe(), env, None)
        assert pol.projector.is_feasible(a, env.gamma_bar)
        env.step(a)
        if env._t >= env.p.steps_per_episode:
            env.reset()


def test_raw_distribution_covers_all_splits_and_unit_interval(env, cfg):
    pol = RandomFeasible(env, cfg)
    splits = np.concatenate([pol.raw_action()["split"] for _ in range(300)])
    assert set(np.unique(splits)) == set(range(cfg["system"]["DNN_LAYERS"] + 1))
    assert abs(np.mean(splits) - cfg["system"]["DNN_LAYERS"] / 2) < 0.25
    aps = np.concatenate([pol.raw_action()["ap"].ravel() for _ in range(300)])
    assert abs(aps.mean() - cfg["random_baseline"]["ap_prob"]) < 0.05


def test_reproducible_for_a_seed_and_seed_sensitive(env, cfg):
    a = [RandomFeasible(env, cfg, seed=3).raw_action()["c"] for _ in range(1)]
    b = [RandomFeasible(env, cfg, seed=3).raw_action()["c"] for _ in range(1)]
    c = [RandomFeasible(env, cfg, seed=4).raw_action()["c"] for _ in range(1)]
    np.testing.assert_array_equal(a[0], b[0])
    assert not np.array_equal(a[0], c[0])


def test_reset_restarts_the_action_sequence(env, cfg):
    pol = RandomFeasible(env, cfg)
    first = pol.raw_action()["r"].copy()
    pol.raw_action()
    pol.reset(env)
    np.testing.assert_array_equal(pol.raw_action()["r"], first)


def test_does_not_touch_the_environment_random_stream(env, cfg):
    pol = RandomFeasible(env, cfg)
    state = copy.deepcopy(env.rng.bit_generator.state)
    for _ in range(5):
        pol.act(env.observe(), env, None)
    assert env.rng.bit_generator.state == state


def test_ignores_state_and_queues(env, cfg):
    p1, p2 = RandomFeasible(env, cfg), RandomFeasible(env, cfg)
    s = env.observe()
    s2 = {k: v + 1e3 for k, v in s.items()}
    a1, a2 = p1.act(s, env, None), p2.act(s2, env, "ignored")
    for k in ACTION_KEYS:
        np.testing.assert_array_equal(a1[k], a2[k])


def test_runs_in_the_shared_runner_and_is_reproducible(cfg):
    def go():
        e = SAGESplitEnv.from_config(cfg)
        return run_policy(cfg, RandomFeasible(e, cfg, seed=7), episodes=2, seed=5, env=e)
    r1, r2 = go(), go()
    assert r1.slots == r2.slots and len(r1.slots) == 16
    assert all(np.isfinite(v) for v in r1.summary().values())
    assert r1.name == "random_projected"


def test_scenario_does_not_depend_on_the_policy(cfg):
    """Common random numbers: after the same number of slots, positions and channels are identical
    whether the random baseline or the heuristic drove the system."""
    from baselines.heuristic import RuleBasedHeuristic
    e1, e2 = SAGESplitEnv.from_config(cfg), SAGESplitEnv.from_config(cfg)
    e1.reset(seed=9); e2.reset(seed=9)
    p1, p2 = RandomFeasible(e1, cfg), RuleBasedHeuristic(e2, cfg)
    for _ in range(6):
        e1.step(p1.act(e1.observe(), e1, None))
        e2.step(p2.act(e2.observe(), e2, None))
    np.testing.assert_array_equal(e1.amm_pos, e2.amm_pos)
    np.testing.assert_array_equal(e1.gamma_bar, e2.gamma_bar)


def test_config_validation(env, cfg):
    c = copy.deepcopy(cfg); c["random_baseline"]["ap_prob"] = 1.5
    with pytest.raises(ValueError):
        RandomFeasible(env, c)


@pytest.mark.parametrize("prob", [0.1, 0.9])
def test_ap_probability_is_configurable(env, cfg, prob):
    c = copy.deepcopy(cfg); c["random_baseline"]["ap_prob"] = prob
    pol = RandomFeasible(env, c)
    aps = np.concatenate([pol.raw_action()["ap"].ravel() for _ in range(400)])
    assert abs(aps.mean() - prob) < 0.04
