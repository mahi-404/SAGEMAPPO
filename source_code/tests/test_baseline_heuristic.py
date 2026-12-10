"""Phase 9 tests: deterministic rule-based heuristic."""

import copy
import inspect

import numpy as np
import pytest

import baselines.heuristic as heur_mod
from algorithms.lyapunov import VirtualQueues
from baselines.heuristic import RuleBasedHeuristic
from baselines.runner import run_policy
from environment.sage_env import ACTION_KEYS, SAGESplitEnv
from utils.config import load_config

CFG = "config/config.yaml"
M = 3


def cfg_small(**heur):
    c = load_config(CFG, overrides={"system": {"N_AMM": 2, "M_AP": M}, "training": {"STEPS_PER_EPISODE": 6}})
    c["heuristic"].update(heur)
    return c


@pytest.fixture()
def cfg():
    return cfg_small()


@pytest.fixture()
def env(cfg):
    e = SAGESplitEnv.from_config(cfg)
    e.reset(seed=1)
    return e


@pytest.fixture()
def h(env, cfg):
    return RuleBasedHeuristic(env, cfg)


def obs_row(gain=(-70.0, -80.0, -85.0), aoi=0.1, energy=1.0, ap_load=(0.0, 0.0, 0.0), mec=0.0):
    """Local observation (layout: gain_db(M), aoi, QE, QA, energy, latency, v_hat, sigma, ap_load(M), mec, task(3))."""
    row = np.zeros(2 * M + 11)
    row[:M] = gain; row[M] = aoi; row[M + 3] = energy
    row[M + 7:2 * M + 7] = ap_load; row[2 * M + 7] = mec
    return row


def info_for(phi, risk, critical=True, phi_min=0.6, n=2):
    k = len(phi)
    return {"critical": np.full((n, k), critical), "phi": np.tile(phi, (n, 1)),
            "phi_min": np.full((n, k), phi_min), "risk": np.tile(risk, (n, 1))}


# ------------------------------------------------------------------ R1 / R2 / R3: split
def test_r1_energy_pressure_forces_local_and_no_aps(h, cfg):
    d = h.decide(0, obs_row(energy=2.6))
    assert d["split"] == h.p.n_layers and d["aps"] == [] and "R1_energy_pressure" in d["fired"]
    assert d["rho"] == 0.0


def test_r2_good_channel_with_mec_capacity_favours_offloading(h):
    d = h.decide(0, obs_row(gain=(-70, -80, -85), mec=0.3))
    assert d["split"] == h.split_offload and "R2_offload_favoured" in d["fired"] and d["aps"]


def test_r2_bad_channel_or_no_capacity_uses_default_split(h):
    assert h.decide(0, obs_row(gain=(-80, -85, -90), mec=0.3))["split"] == h.split_default
    d = h.decide(0, obs_row(gain=(-70, -80, -85), mec=0.9))
    assert "R2_offload_favoured" not in d["fired"]


def test_energy_pressure_beats_offload_favour(h):
    d = h.decide(0, obs_row(gain=(-60, -60, -60), mec=0.0, energy=3.0))
    assert d["split"] == h.p.n_layers and "R2_offload_favoured" not in d["fired"]


def test_r3_mec_overload_moves_the_split_deeper_but_never_beyond_local(h):
    d = h.decide(0, obs_row(gain=(-80, -85, -90), mec=0.95))
    assert d["split"] == min(h.p.n_layers, h.split_default + h.mec_shift) and "R3_mec_overloaded" in d["fired"]
    c = cfg_small(mec_shift=10)
    hh = RuleBasedHeuristic(SAGESplitEnv.from_config(c), c)
    assert hh.decide(0, obs_row(gain=(-80, -85, -90), mec=0.95))["split"] == hh.p.n_layers
    assert "R3_mec_overloaded" not in h.decide(0, obs_row(energy=3.0, mec=0.95))["fired"]   # local: nothing to reduce


# ------------------------------------------------------------------ R4: AP selection
def test_r4_overloaded_ap_is_skipped_for_the_next_feasible_one(h):
    d = h.decide(0, obs_row(gain=(-70, -72, -85), ap_load=(0.9, 0.1, 0.1), mec=0.3))
    assert d["aps"] == [1] and "R4_ap_skipped" in d["fired"]


def test_r4_all_overloaded_falls_back_to_the_best_gain_ap(h):
    d = h.decide(0, obs_row(gain=(-70, -72, -85), ap_load=(0.9, 0.95, 0.99), mec=0.3))
    assert d["aps"] == [0]


def test_ap_count_and_ordering_by_gain():
    c = cfg_small(ap_count=2)
    hh = RuleBasedHeuristic(SAGESplitEnv.from_config(c), c)
    d = hh.decide(0, obs_row(gain=(-85, -70, -75), mec=0.3))
    assert d["aps"] == [1, 2]


# ------------------------------------------------------------------ R5: AoI
def test_r5_high_aoi_boosts_frame_rate(h):
    base = h.decide(0, obs_row(aoi=0.1, mec=0.3))
    hi = h.decide(0, obs_row(aoi=0.45, mec=0.3))
    assert base["r"] == h.r_base and hi["r"] == h.r_boost and "R5_aoi_high" in hi["fired"]
    assert hi["r"] > base["r"]


def test_r5_boost_respects_the_energy_limit_unless_configured():
    row = obs_row(aoi=0.9, energy=3.0)
    c = cfg_small()
    assert RuleBasedHeuristic(SAGESplitEnv.from_config(c), c).decide(0, row)["r"] == float(c["heuristic"]["r_base_frac"])
    c2 = cfg_small(aoi_boost_under_energy_pressure=True)
    assert RuleBasedHeuristic(SAGESplitEnv.from_config(c2), c2).decide(0, row)["r"] == float(c2["heuristic"]["r_boost_frac"])


# ------------------------------------------------------------------ R6 / R7: feedback
def test_r6_low_fidelity_raises_c_then_relaxes(h):
    low = info_for(phi=[0.3, 0.9], risk=[0.0, 0.0])
    ok = info_for(phi=[0.9, 0.9], risk=[0.0, 0.0])
    h.update(low)
    assert h.c_level[0] == pytest.approx(h.c_base + h.c_step)
    assert "R6_fidelity_low" in h.decide(0, obs_row())["fired"]
    for _ in range(10):
        h.update(low)
    assert h.c_level[0] == 1.0                                       # capped at "no compression"
    for _ in range(10):
        h.update(ok)
    assert h.c_level[0] == pytest.approx(h.c_base)                   # relaxed, not below base


def test_r6_only_critical_objects_count(h):
    h.update(info_for(phi=[0.1], risk=[0.0], critical=False))
    assert h.c_level[0] == pytest.approx(h.c_base)


def test_r7_high_risk_reduces_generation_then_recovers(h):
    risky = info_for(phi=[0.9], risk=[0.29])
    calm = info_for(phi=[0.9], risk=[0.0])
    h.update(risky)
    assert h.rho_level[0] == pytest.approx(h.rho_base - h.rho_step)
    assert "R7_risk_high" in h.decide(0, obs_row(mec=0.3))["fired"]
    for _ in range(10):
        h.update(risky)
    assert h.rho_level[0] == 0.0
    for _ in range(10):
        h.update(calm)
    assert h.rho_level[0] == pytest.approx(h.rho_base)
    h.update(info_for(phi=[0.9], risk=[0.29], critical=False))
    assert h.rho_level[0] == pytest.approx(h.rho_base)               # non-critical risk ignored


def test_reset_restores_base_levels(h):
    h.update(info_for(phi=[0.1], risk=[0.29]))
    h.reset(h.env)
    assert (h.c_level == h.c_base).all() and (h.rho_level == h.rho_base).all()


# ------------------------------------------------------------------ configurable thresholds
def test_thresholds_are_configurable():
    row = obs_row(gain=(-80, -85, -90), mec=0.3)
    c1, c2 = cfg_small(ch_good_db=-75.0), cfg_small(ch_good_db=-85.0)
    d1 = RuleBasedHeuristic(SAGESplitEnv.from_config(c1), c1).decide(0, row)
    d2 = RuleBasedHeuristic(SAGESplitEnv.from_config(c2), c2).decide(0, row)
    assert d1["split"] != d2["split"]
    row_e = obs_row(energy=2.0)
    ca, cb = cfg_small(energy_hi_frac=1.0), cfg_small(energy_hi_frac=0.5)
    assert RuleBasedHeuristic(SAGESplitEnv.from_config(ca), ca).decide(0, row_e)["split"] != \
        RuleBasedHeuristic(SAGESplitEnv.from_config(cb), cb).decide(0, row_e)["split"]


def test_every_documented_threshold_exists_in_the_config():
    keys = set(load_config(CFG)["heuristic"])
    for k in ("energy_hi_frac", "ch_good_db", "mec_hi", "ap_hi", "aoi_hi_frac", "fidelity_margin",
              "risk_hi_frac", "c_base", "rho_base"):
        assert k in keys


def test_config_validation(cfg, env):
    for key, val in (("split_offload", 99), ("ap_count", 0), ("c_base", 0.01), ("r_base_frac", 2.0),
                     ("p_comm_frac", 0.9), ("mec_shift", -1)):
        c = copy.deepcopy(cfg); c["heuristic"][key] = val
        with pytest.raises(ValueError):
            RuleBasedHeuristic(env, c)


# ------------------------------------------------------------------ determinism, independence from learning
def test_deterministic_no_randomness_no_learning_no_queues(env, cfg):
    h = RuleBasedHeuristic(env, cfg)
    import ast
    tree = ast.parse(inspect.getsource(heur_mod))
    modules = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | \
              {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not any(m and (m.startswith(("torch", "models", "random")) or m in ("algorithms.ppo", "algorithms.lyapunov",
                   "algorithms.primal_dual")) for m in modules), modules
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | \
            {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert not names & {"random", "default_rng", "rng", "q_energy", "q_aoi", "queues"}, names
    state = copy.deepcopy(env.rng.bit_generator.state)
    s = env.observe()
    q0, q1 = VirtualQueues.from_env(env), VirtualQueues.from_env(env)
    q1.q_energy[:] = 1e6; q1.q_aoi[:] = 1e6
    a0, a1, a2 = h.act(s, env, q0), h.act(s, env, q1), h.act(s, env, q0)
    assert env.rng.bit_generator.state == state
    for k in ACTION_KEYS:
        np.testing.assert_array_equal(a0[k], a1[k]); np.testing.assert_array_equal(a0[k], a2[k])


def test_actions_are_feasible_complete_and_equal_share(env, cfg):
    h = RuleBasedHeuristic(env, cfg)
    raw = h.raw_action(env.observe()["local"], env.gamma_bar)
    assert set(raw) == set(ACTION_KEYS)
    assert raw["b_comm"][0] == pytest.approx(raw["b_comm"][1]) and raw["f_mec"][0] == pytest.approx(raw["f_mec"][1])
    assert raw["p_comm"][0] == pytest.approx(raw["p_comm"][1])
    a = h.act(env.observe(), env, None)
    assert h.projector.is_feasible(a, env.gamma_bar)


# ------------------------------------------------------------------ runner integration
def test_runner_feeds_back_info_every_slot_and_runs_end_to_end(cfg):
    e = SAGESplitEnv.from_config(cfg)
    h = RuleBasedHeuristic(e, cfg)
    calls = []
    orig = h.update
    h.update = lambda info: (calls.append(info["t"]), orig(info))[1]
    res = run_policy(cfg, h, episodes=2, seed=3, env=e)
    assert len(calls) == len(res.slots) == 12
    assert all(np.isfinite(v) for v in res.summary().values())
    assert res.name == "heuristic"


def test_runner_is_reproducible_for_the_heuristic(cfg):
    def go():
        e = SAGESplitEnv.from_config(cfg)
        return run_policy(cfg, RuleBasedHeuristic(e, cfg), episodes=2, seed=5, env=e).slots
    assert go() == go()


def test_feedback_changes_behaviour_over_a_run(cfg):
    """With a very strict fidelity margin the C-level must rise during a run (R6 is wired end to end)."""
    c = cfg_small(fidelity_margin=50.0)
    e = SAGESplitEnv.from_config(c)
    h = RuleBasedHeuristic(e, c)
    run_policy(c, h, episodes=1, seed=2, env=e)
    assert (h.c_level > h.c_base).all()


def test_scales_to_more_amms():
    c = load_config(CFG, overrides={"system": {"N_AMM": 4, "M_AP": 3}, "training": {"STEPS_PER_EPISODE": 3}})
    e = SAGESplitEnv.from_config(c)
    res = run_policy(c, RuleBasedHeuristic(e, c), episodes=1, seed=0, env=e)
    assert len(res.slots) == 3
