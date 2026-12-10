"""Constraint-violation tests (C1-C12), exercised through the environment."""

import numpy as np
import pytest

from environment.sage_env import SAGESplitEnv
from utils.config import load_config


def make_env(**system):
    env = SAGESplitEnv.from_config(load_config(overrides={"system": system} if system else None))
    env.reset(seed=7)
    return env


def step(env, **overrides):
    action = env.sample_feasible_action()
    for key, value in overrides.items():
        action[key] = np.broadcast_to(np.asarray(value, dtype=action[key].dtype), action[key].shape).copy()
    return action, env.step(action)[4]


def test_sampled_actions_have_no_resource_violations():
    env = make_env()
    for _ in range(30):
        _, info = step(env)
        v = info["violations"]
        assert v["mec_capacity"] <= 1e-6 and v["mec_urllc"] <= 1e-6
        assert v["radio_bw_ul"] <= 1e-6 and v["radio_bw_dl"] <= 1e-6
        assert np.all(v["radio_power"] <= 1e-12) and np.all(v["association"] == 0)
        assert np.all(v["fronthaul"] <= 1e-6) and np.all(v["domain"] <= 1e-12)


def test_power_conservation_violation_detected():
    env = make_env()
    pmax = env.p.radio.P_max_w
    _, info = step(env, p_comm=pmax, p_sens=pmax)
    np.testing.assert_allclose(info["violations"]["radio_power"], pmax)


def test_bandwidth_conservation_violation_detected():
    env = make_env()
    n, bmax = env.p.n_amm, env.p.radio.B_ul_max_hz
    _, info = step(env, b_comm=bmax / n, b_sens=bmax / n)  # total = 2 * B_max
    assert info["violations"]["radio_bw_ul"] == pytest.approx(bmax)


def test_mec_capacity_violation_detected():
    env = make_env()
    ftot = env.p.compute.F_total_flops
    _, info = step(env, f_mec=ftot, f_mec_gen=ftot)
    assert info["violations"]["mec_capacity"] == pytest.approx(2 * env.p.n_amm * ftot - ftot)


def test_urllc_reserved_compute_violation_detected():
    env = make_env()
    p = env.p.compute
    f = np.full(env.p.n_amm, 1e9)
    f[0] = 2.0 * p.F_urllc_flops  # AMM 0 is in S_URLLC
    _, info = step(env, f_mec=f, f_mec_gen=1e9)
    assert info["violations"]["mec_capacity"] == 0.0
    assert info["violations"]["mec_urllc"] == pytest.approx(f[0] - p.F_urllc_flops)


def test_ap_association_limit_detected():
    env = make_env()
    _, info = step(env, ap=1.0)  # all M=3 APs selected, limit is 2
    np.testing.assert_allclose(info["violations"]["association"], env.p.n_ap - env.p.radio.max_aps_per_amm)


def test_offloading_without_ap_detected():
    env = make_env()
    _, info = step(env, split=0, ap=0.0)
    assert np.all(info["violations"]["no_ap_offload"] == 1.0)
    assert np.isfinite(info["latency"]).all()  # outage handled, not NaN


def test_fully_local_without_ap_is_allowed():
    env = make_env()
    _, info = step(env, split=env.p.n_layers, ap=0.0)
    assert np.all(info["violations"]["no_ap_offload"] == 0.0)


def test_fronthaul_overload_detected_and_removed_by_reassociation():
    env = make_env(N_AMM=10)
    ap = np.zeros((10, 3))
    ap[:, 0] = 1.0
    _, info = step(env, split=0, c=1.0, ap=ap)
    cap = env.p.radio.fronthaul_capacity_bits
    assert info["violations"]["fronthaul"][0] == pytest.approx(10 * 6e6 - cap)
    assert np.all(info["violations"]["fronthaul"][1:] == 0.0)


def test_risk_violation_matches_eq28():
    env = make_env()
    cmin = env.p.radio.c_min
    _, info = step(env, rho_gen=1.0, c=cmin)
    g = info["violations"]["risk"]
    crit = info["critical"]
    expected = np.maximum(info["risk"] - env.p.semantic.risk_max, 0.0) * crit
    np.testing.assert_allclose(g, expected)
    assert g.sum() > 0 and np.all(g[~crit] == 0.0)  # only critical classes are constrained


def test_no_risk_without_generative_reconstruction():
    env = make_env()
    _, info = step(env, rho_gen=0.0)
    assert np.all(info["risk"] == 0.0) and np.all(info["violations"]["risk"] == 0.0)


def test_domain_violation_reported_not_silently_fixed():
    env = make_env()
    action, info = step(env, c=2.0)
    assert np.all(info["violations"]["domain"] > 0)
    assert np.all(info["action"]["c"] == 2.0)  # raw action preserved
    assert info["numerical_flags"]["domain_clipped_amms"] == env.p.n_amm


def test_queue_instability_detected():
    env = make_env()
    _, info = step(env, split=0, f_mec=1e8)
    assert np.all(info["rho_queue"] > 1.0) and np.all(info["violations"]["queue_stability"] > 0)
    assert np.all(info["queue_delay"] == env.p.compute.latency_cap_s)


def test_feasibility_c5_matches_definition():
    env = make_env()
    action, info = step(env)
    expected = np.maximum(info["latency"] - 1.0 / action["r"], 0.0)
    np.testing.assert_allclose(info["violations"]["feasibility"], expected)


def test_urllc_violation_matches_eq25():
    env = make_env()
    _, info = step(env)
    np.testing.assert_allclose(
        info["violations"]["url"], np.maximum(info["h_th"] - info["h_max"], 0.0))
    np.testing.assert_allclose(info["h_max"], -info["gamma_bar_agg"] * np.log(1 - env.p.mission.eps_urllc))


def test_battery_and_freshness_deficits():
    env = make_env()
    _, info = step(env)
    m = env.p.mission
    v = info["violations"]
    np.testing.assert_allclose(v["battery_deficit"], np.maximum(info["energy"] - m.p_budget_w * m.slot_duration_s, 0))
    np.testing.assert_allclose(v["freshness_deficit"], np.maximum(info["aoi"] - m.aoi_max_s, 0))
    np.testing.assert_allclose(v["freshness_deficit_next"], np.maximum(info["aoi_next"] - m.aoi_max_s, 0))


def test_aggregate_costs_eqs_29_to_32():
    env = make_env()
    _, info = step(env, rho_gen=1.0, c=env.p.radio.c_min)
    v, crit = info["violations"], info["critical"]
    n_crit = max(crit.sum(), 1)
    assert info["G"]["url"] == pytest.approx(v["url"].mean())
    assert info["G"]["trk"] == pytest.approx(v["trk"].sum() / n_crit)
    assert info["G"]["sem"] == pytest.approx(v["sem"].sum() / n_crit)
    assert info["G"]["risk"] == pytest.approx(v["risk"].sum() / n_crit)


def test_every_violation_is_reported_separately():
    env = make_env()
    _, info = step(env)
    expected = {"url", "trk", "sem", "risk", "feasibility", "mec_capacity", "mec_urllc",
                "radio_power", "radio_bw_ul", "radio_bw_dl", "association", "no_ap_offload",
                "fronthaul", "battery_deficit", "freshness_deficit", "queue_stability", "domain"}
    assert expected <= set(info["violations"])
