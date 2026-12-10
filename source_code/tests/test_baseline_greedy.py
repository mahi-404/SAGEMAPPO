"""Phase 7 tests: nominal evaluator, shared runner and the Lyapunov + Greedy baseline."""

import copy
import inspect
import time

import numpy as np
import pytest

import baselines.lyapunov_greedy as greedy_mod
from algorithms.lyapunov import VirtualQueues, lyapunov_reward, reward_kwargs
from algorithms.primal_dual import CONSTRAINT_KEYS, constraint_costs
from baselines.lyapunov_greedy import Design, LyapunovGreedy, Score
from baselines.runner import run_policy
from environment.sage_env import ACTION_KEYS, SAGESplitEnv
from utils.config import load_config

CFG = "config/config.yaml"


def small_cfg(**over):
    ov = {"system": {"N_AMM": 2, "M_AP": 2}, "training": {"STEPS_PER_EPISODE": 6}}
    ov.update(over)
    return load_config(CFG, overrides=ov)


@pytest.fixture()
def cfg():
    return small_cfg()


@pytest.fixture()
def env(cfg):
    e = SAGESplitEnv.from_config(cfg)
    e.reset(seed=3)
    return e


# ------------------------------------------------------------------ nominal evaluator
def test_nominal_evaluation_has_no_side_effects(env):
    rng = np.random.default_rng(0)
    a = env.sample_feasible_action(rng)
    ref = copy.deepcopy(env)
    for _ in range(3):
        env.evaluate_nominal(a)
    assert env.rng.bit_generator.state == ref.rng.bit_generator.state     # no random numbers drawn
    assert env._t == ref._t
    np.testing.assert_array_equal(env.aoi, ref.aoi)
    np.testing.assert_array_equal(env.amm_pos, ref.amm_pos)
    # the next real step is bit-identical whether or not we evaluated first
    _, r1, *_ = env.step(a)
    _, r2, *_ = ref.step(a)
    assert r1 == r2


def test_nominal_evaluation_is_deterministic(env):
    a = env.sample_feasible_action(np.random.default_rng(1))
    i1, i2 = env.evaluate_nominal(a), env.evaluate_nominal(a)
    for k in ("utility", "energy", "latency", "aoi_next", "iou"):
        np.testing.assert_array_equal(i1[k], i2[k])


def test_nominal_requires_reset():
    e = SAGESplitEnv.from_config(small_cfg())
    with pytest.raises(RuntimeError):
        e.evaluate_nominal({})


def test_nominal_matches_step_when_nothing_is_random(env, cfg):
    """All-local split: no channel use, so energy/latency/AoI/delivery agree exactly with a real step
    (utility differs only through the sensing noise in the IoU)."""
    L = cfg["system"]["DNN_LAYERS"]
    a = env.sample_feasible_action(np.random.default_rng(2))
    a["split"][:] = L; a["ap"][:] = 0; a["rho_gen"][:] = 0
    nom = env.evaluate_nominal(a)
    _, _, _, _, real = env.step(a)
    for k in ("energy", "latency", "aoi_next", "delivery_success"):
        np.testing.assert_allclose(nom[k], real[k], rtol=1e-12)


def test_nominal_is_close_to_mean_of_stochastic_outcomes(cfg):
    """Jensen gap sanity check: the nominal latency/energy of an offloading action is within
    a modest band of the Monte-Carlo mean over fading draws."""
    e = SAGESplitEnv.from_config(cfg); e.reset(seed=4)
    a = e.sample_feasible_action(np.random.default_rng(3)); a["split"][:] = 1
    from algorithms.feasibility import FeasibilityProjector
    a, _ = FeasibilityProjector.from_config(e, cfg).project(a, e.gamma_bar)
    nom = e.evaluate_nominal(a)
    samples = [e._evaluate(e._validate_action(a), stochastic=True)[0] for _ in range(400)]
    for k in ("latency", "energy"):
        mc = np.mean([s[k] for s in samples], axis=0)
        assert np.all(np.abs(nom[k] - mc) <= 0.35 * np.abs(mc) + 1e-9), (k, nom[k], mc)


# ------------------------------------------------------------------ candidate machinery
def test_no_learning_machinery_is_imported():
    src = inspect.getsource(greedy_mod)
    for banned in ("import torch", "from torch", "algorithms.ppo", "models."):
        assert banned not in src
    assert "lyapunov_reward" in src                      # it does use the Lyapunov objective


def test_build_raw_produces_valid_shapes_and_domain(env, cfg):
    g = LyapunovGreedy(env, cfg)
    designs = [g.default_design() for _ in range(2)]
    raw = g.build_raw(designs, env.gamma_bar)
    assert set(raw) == set(ACTION_KEYS)
    assert raw["ap"].shape == (2, 2) and raw["split"].shape == (2,)
    env._validate_action(raw)                            # accepted by the environment


def test_stage_candidates_cover_all_levels(env, cfg):
    g = LyapunovGreedy(env, cfg)
    d = g.default_design()
    L = cfg["system"]["DNN_LAYERS"]
    sp = g.stage_candidates(d, "split_ap")
    assert {c.split for c in sp} == set(range(L + 1))
    assert {c.ap_mode for c in sp if c.split < L} == {1, 2}
    assert sorted({c.c for c in g.stage_candidates(d, "c")}) == sorted(cfg["greedy"]["c_levels"])
    assert len(g.stage_candidates(d, "bw")) == len(cfg["greedy"]["bw_levels"])


def test_ap_choice_is_the_best_gain_aps(cfg):
    c = small_cfg(system={"N_AMM": 2, "M_AP": 4})
    e = SAGESplitEnv.from_config(c); e.reset(seed=5)
    g = LyapunovGreedy(e, c)
    d = Design(**{**g.default_design().__dict__, "split": 1, "ap_mode": 2})
    raw = g.build_raw([d, d], e.gamma_bar)
    for i in range(2):
        chosen = set(np.flatnonzero(raw["ap"][i]))
        assert chosen == set(np.argsort(-e.gamma_bar[i])[:2])


def test_every_scored_candidate_action_is_feasible(env, cfg):
    g = LyapunovGreedy(env, cfg)
    gamma = env.gamma_bar
    qe = qa = np.zeros(2)
    designs = [g.default_design() for _ in range(2)]
    n = 0
    for i in range(2):
        for stage in g.stages:
            for cand in g.stage_candidates(designs[i], stage):
                res = g.score(designs[:i] + [cand] + designs[i + 1:], gamma, qe, qa, focus=i)
                if res is not None:
                    assert g.final_proj.is_feasible(res[1], gamma)
                    n += 1
    assert n > 20


def test_returned_action_is_feasible_and_complete(env, cfg):
    g = LyapunovGreedy(env, cfg)
    a, diag = g.decide(np.zeros(2), np.zeros(2))
    assert set(a) == set(ACTION_KEYS)
    assert g.final_proj.is_feasible(a, env.gamma_bar)
    assert diag["n_eval"] > 20


def test_greedy_never_worse_than_its_starting_point(env, cfg):
    g = LyapunovGreedy(env, cfg)
    for qe in (np.zeros(2), np.full(2, 500.0)):
        _, diag = g.decide(qe, np.zeros(2))
        assert not diag["initial_score"].better_than(diag["score"], g.slack)


def test_decision_is_deterministic_and_consumes_no_randomness(env, cfg):
    g = LyapunovGreedy(env, cfg)
    state = copy.deepcopy(env.rng.bit_generator.state)
    a1, _ = g.decide(np.zeros(2), np.zeros(2))
    a2, _ = g.decide(np.zeros(2), np.zeros(2))
    assert env.rng.bit_generator.state == state
    for k in ACTION_KEYS:
        np.testing.assert_array_equal(a1[k], a2[k])


def starved_design(g, split=0, pc=0.001, bw=0.01, r=1.0):
    from dataclasses import replace
    return replace(g.default_design(), split=split, ap_mode=1, pc=pc, bw=bw, r=r, c=1.0)


def test_unrealisable_candidate_is_skipped_for_the_focused_amm():
    c = small_cfg()
    e = SAGESplitEnv.from_config(c); e.reset(seed=0)
    g = LyapunovGreedy(e, c)
    designs = [starved_design(g), g.default_design()]
    gamma = e.gamma_bar
    assert g.score(designs, gamma, np.zeros(2), np.zeros(2), focus=0) is None     # projector must change the split
    assert g.score(designs, gamma, np.zeros(2), np.zeros(2), focus=None) is not None


def test_violating_design_has_positive_safety_excess_and_chosen_action_does_not():
    c = small_cfg()
    e = SAGESplitEnv.from_config(c); e.reset(seed=0)
    g = LyapunovGreedy(e, c)
    bad = [starved_design(g, pc=0.01, bw=0.05), g.default_design()]
    sc, _ = g.score(bad, e.gamma_bar, np.zeros(2), np.zeros(2), focus=None)
    assert sc.excess > 1.0                                    # nominal URLLC violation is large
    _, diag = g.decide(np.zeros(2), np.zeros(2))
    assert diag["score"].excess <= g.slack


# ------------------------------------------------------------------ selection rule
def test_selection_rule_feasible_beats_infeasible_then_reward():
    s = 1e-3
    feas_low = Score(0.0, 10.0); feas_high = Score(0.0, 50.0)
    inf_high = Score(0.5, 1e6); inf_low = Score(0.1, 1.0)
    assert feas_low.better_than(inf_high, s)                 # feasibility first, even with less reward
    assert not inf_high.better_than(feas_low, s)
    assert feas_high.better_than(feas_low, s) and not feas_low.better_than(feas_high, s)
    assert inf_low.better_than(inf_high, s)                  # both infeasible: smaller excess wins
    assert Score(5e-4, 9.0).better_than(Score(0.0, 8.0), s)  # within slack counts as feasible
    assert Score(0.3, 9.0).better_than(Score(0.3, 8.0), s)   # equal excess: reward breaks the tie


# ------------------------------------------------------------------ Lyapunov queues are used
def test_large_energy_queue_lowers_chosen_energy(cfg):
    e = SAGESplitEnv.from_config(cfg); e.reset(seed=6)
    g = LyapunovGreedy(e, cfg)
    energy = {}
    for name, qe in (("none", np.zeros(2)), ("heavy", np.full(2, 5000.0))):
        a, _ = g.decide(qe, np.zeros(2))
        energy[name] = float(np.mean(e.evaluate_nominal(a)["energy"]))
    assert energy["heavy"] <= energy["none"] + 1e-9
    assert energy["heavy"] < energy["none"] - 1e-6


def test_aoi_queue_matters_only_with_the_next_slot_aoi_term():
    base = small_cfg()
    outcomes = {}
    for mode in ("next", "current"):
        c = copy.deepcopy(base); c["greedy"]["aoi_term"] = mode
        e = SAGESplitEnv.from_config(c); e.reset(seed=7)
        g = LyapunovGreedy(e, c)
        a0, _ = g.decide(np.zeros(2), np.zeros(2))
        a1, _ = g.decide(np.zeros(2), np.full(2, 1e7))
        i0, i1 = e.evaluate_nominal(a0), e.evaluate_nominal(a1)
        outcomes[mode] = (float(np.mean(i0["aoi_next"])), float(np.mean(i1["aoi_next"])),
                          all(np.array_equal(a0[k], a1[k]) for k in ACTION_KEYS))
    assert outcomes["current"][2]                        # Eq. (23) literal: AoI queue cannot change the choice
    assert outcomes["next"][1] <= outcomes["next"][0] + 1e-9


def test_objective_equals_eq23_on_the_chosen_candidate(env, cfg):
    g = LyapunovGreedy(env, cfg)
    qe, qa = np.array([3.0, 8.0]), np.array([0.1, 0.4])
    a, diag = g.decide(qe, qa)
    info = env.evaluate_nominal(a)
    aoi = info["aoi_next"] if cfg["greedy"]["aoi_term"] == "next" else info["aoi"]
    r_l, _ = lyapunov_reward(utility=info["utility"], energy_j=info["energy"], q_energy=qe, q_aoi=qa,
                             aoi_s=aoi, **reward_kwargs(cfg))
    assert diag["score"].reward == pytest.approx(r_l, rel=1e-9)


def test_safety_excess_in_score_matches_constraint_costs(env, cfg):
    g = LyapunovGreedy(env, cfg)
    a, diag = g.decide(np.zeros(2), np.zeros(2))
    costs = constraint_costs(env.evaluate_nominal(a), g.url_mode)
    excess = sum(max(0.0, costs[k] - g.tol[k]) for k in CONSTRAINT_KEYS)
    assert diag["score"].excess == pytest.approx(excess)


# ------------------------------------------------------------------ shared runner
class Fixed:
    name = "fixed"

    def __init__(self, split):
        self.split = split

    def reset(self, env):
        self.rng = np.random.default_rng(0)

    def act(self, state, env, queues):
        a = env.sample_feasible_action(self.rng)
        a["split"][:] = self.split
        return a


def test_runner_records_metrics_and_advances_queues(cfg):
    res = run_policy(cfg, Fixed(0), episodes=2, seed=1)
    assert len(res.slots) == 12 and len(res.episodes) == 2
    s = res.summary()
    assert all(np.isfinite(v) for v in s.values())
    assert res.slots[0]["q_energy"] >= 0 and res.slots[0]["lyapunov"] >= 0
    for k in ("r_lyapunov", "utility", "energy", "aoi", "delivery", "G_url", "q_energy", "offload_frac"):
        assert k in s


def test_runner_reward_and_queues_follow_equations(cfg):
    """Replay one slot by hand and compare with the runner's first record."""
    env = SAGESplitEnv.from_config(cfg)
    pol = Fixed(1)
    res = run_policy(cfg, pol, episodes=1, seed=2, env=env)
    env2 = SAGESplitEnv.from_config(cfg); env2.reset(seed=2); pol.reset(env2)
    q = VirtualQueues.from_env(env2)
    _, _, _, _, info = env2.step(pol.act(env2.observe(), env2, q))
    r_l, _ = lyapunov_reward(utility=info["utility"], energy_j=info["energy"], q_energy=q.q_energy,
                             q_aoi=q.q_aoi, aoi_s=info["aoi"], **reward_kwargs(cfg))
    assert res.slots[0]["r_lyapunov"] == pytest.approx(r_l)
    q.update(info["energy"], info["aoi"])
    assert res.slots[0]["q_energy"] == pytest.approx(float(np.mean(q.q_energy)))


def test_runner_queue_persistence_flag(cfg):
    keep = run_policy(cfg, Fixed(4), episodes=2, seed=3)            # all-local: AoI queue builds
    c2 = copy.deepcopy(cfg); c2["lyapunov"]["reset_queues_each_episode"] = True
    reset = run_policy(c2, Fixed(4), episodes=2, seed=3)
    assert keep.slots[5]["q_energy"] > 0                              # all-local energy exceeds the budget
    assert keep.slots[6]["q_energy"] > keep.slots[5]["q_energy"]      # carried into episode 2 and still growing
    assert reset.slots[6]["q_energy"] < 0.5 * keep.slots[6]["q_energy"]   # restarted from zero


def test_runner_is_reproducible_and_common_random_numbers(cfg):
    a = run_policy(cfg, Fixed(1), episodes=1, seed=9).slots
    b = run_policy(cfg, Fixed(1), episodes=1, seed=9).slots
    assert a == b
    c = run_policy(cfg, Fixed(1), episodes=1, seed=10).slots
    assert a != c


def test_runner_validation(cfg):
    with pytest.raises(ValueError):
        run_policy(cfg, Fixed(1), episodes=0, seed=0)


# ------------------------------------------------------------------ the baseline end to end
def test_greedy_runs_end_to_end_with_finite_metrics(cfg, env):
    res = run_policy(cfg, LyapunovGreedy(env, cfg), episodes=2, seed=4, env=env)
    assert all(np.isfinite(v) for v in res.summary().values())


def test_greedy_beats_random_and_keeps_safety_on_the_same_scenarios(cfg):
    class Rand:
        name = "random"
        def reset(self, env): self.rng = np.random.default_rng(0)
        def act(self, state, env, q): return env.sample_feasible_action(self.rng)
    e1 = SAGESplitEnv.from_config(cfg)
    g = run_policy(cfg, LyapunovGreedy(e1, cfg), episodes=2, seed=11, env=e1).summary()
    r = run_policy(cfg, Rand(), episodes=2, seed=11).summary()
    assert g["r_lyapunov"] > r["r_lyapunov"]
    assert g["G_url"] <= r["G_url"] and g["aoi"] <= r["aoi"] + 1e-9 and g["energy"] <= r["energy"] + 1e-9


def test_greedy_runtime_is_manageable(cfg, env):
    g = LyapunovGreedy(env, cfg)
    t = time.time(); g.decide(np.zeros(2), np.zeros(2))
    assert time.time() - t < 2.0


def test_config_validation(cfg, env):
    for key, val in (("stages", ["nope"]), ("passes", 0), ("aoi_term", "later"), ("c_levels", [])):
        c = copy.deepcopy(cfg); c["greedy"][key] = val
        with pytest.raises(ValueError):
            LyapunovGreedy(env, c)


def test_scales_to_larger_systems():
    c = load_config(CFG, overrides={"system": {"N_AMM": 4, "M_AP": 3}, "training": {"STEPS_PER_EPISODE": 3}})
    e = SAGESplitEnv.from_config(c); e.reset(seed=0)
    a, diag = LyapunovGreedy(e, c).decide(np.zeros(4), np.zeros(4))
    assert LyapunovGreedy(e, c).final_proj.is_feasible(a, e.gamma_bar)
