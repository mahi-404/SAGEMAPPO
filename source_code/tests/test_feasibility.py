"""Phase 3: feasibility projection / action repair (Eqs. (46)-(52))."""

import numpy as np
import pytest

from algorithms import feasibility as fz
from algorithms.feasibility import FeasibilityProjector
from environment import latency
from environment.sage_env import ACTION_KEYS, SAGESplitEnv
from utils.config import load_config


def make(system=None, projection="simplex", env_overrides=None, **kw):
    overrides = {}
    if system:
        overrides["system"] = system
    if env_overrides:
        overrides["env"] = env_overrides
    cfg = load_config(overrides=overrides or None)
    env = SAGESplitEnv.from_config(cfg)
    env.reset(seed=5)
    return env, FeasibilityProjector(env, projection=projection, **kw)


def base_action(env, split=None):
    """A clean, structurally feasible local-ish action to perturb in tests."""
    n, m, L = env.p.n_amm, env.p.n_ap, env.p.n_layers
    rd, cp = env.p.radio, env.p.compute
    return {
        "split": np.full(n, L if split is None else split),
        "ap": np.eye(n, m) if m >= n else np.tile(np.eye(1, m), (n, 1)),
        "c": np.full(n, 0.5), "r": np.full(n, 10.0),
        "f_loc": np.full(n, cp.f_loc_max_hz),
        "f_mec": np.full(n, cp.F_total_flops / (4 * n)),
        "f_mec_gen": np.full(n, cp.F_total_flops / (4 * n)),
        "rho_gen": np.zeros(n),
        "b_comm": np.full(n, 0.4 * rd.B_ul_max_hz / n), "b_sens": np.full(n, 0.4 * rd.B_ul_max_hz / n),
        "p_comm": np.full(n, 0.4 * rd.P_max_w), "p_sens": np.full(n, 0.4 * rd.P_max_w),
    }


def wild_action(env, rng):
    """Deliberately invalid raw action: out-of-domain, over capacity, non-binary AP scores."""
    n, m, L = env.p.n_amm, env.p.n_ap, env.p.n_layers
    rd, cp = env.p.radio, env.p.compute
    return {
        "split": rng.integers(-2, L + 4, size=n).astype(float),
        "ap": rng.uniform(-1.0, 2.0, size=(n, m)),
        "c": rng.uniform(-1.0, 3.0, size=n),
        "r": rng.uniform(-10.0, 100.0, size=n),
        "f_loc": rng.uniform(0.0, 5 * cp.f_loc_max_hz, size=n),
        "f_mec": rng.uniform(-0.5, 3.0, size=n) * cp.F_total_flops,
        "f_mec_gen": rng.uniform(-0.5, 3.0, size=n) * cp.F_total_flops,
        "rho_gen": rng.uniform(-1.0, 2.0, size=n),
        "b_comm": rng.uniform(-0.5, 3.0, size=n) * rd.B_ul_max_hz,
        "b_sens": rng.uniform(-0.5, 3.0, size=n) * rd.B_ul_max_hz,
        "p_comm": rng.uniform(-0.5, 3.0, size=n) * rd.P_max_w,
        "p_sens": rng.uniform(-0.5, 3.0, size=n) * rd.P_max_w,
    }


# ----------------------------------------------------------- simplex projection
def test_simplex_noop_when_it_fits():
    x = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(fz.project_capped_simplex(x, 10.0), x)


def test_simplex_clips_negatives_and_meets_cap():
    y = fz.project_capped_simplex(np.array([-3.0, 4.0, 5.0, 1.0]), 6.0)
    assert np.all(y >= 0) and y.sum() == pytest.approx(6.0)
    assert y[0] == 0.0


def test_simplex_is_the_euclidean_projection():
    """No feasible point may be closer to x than the projection (random probes)."""
    rng = np.random.default_rng(0)
    x, cap = rng.uniform(0, 5, 6), 7.0
    y = fz.project_capped_simplex(x, cap)
    best = np.linalg.norm(y - x)
    for _ in range(2000):
        z = rng.dirichlet(np.ones(6)) * cap * rng.uniform(0, 1)
        assert np.linalg.norm(z - x) >= best - 1e-9


def test_simplex_idempotent_and_zero_cap():
    x = np.array([5.0, 1.0, 9.0])
    y = fz.project_capped_simplex(x, 4.0)
    np.testing.assert_allclose(fz.project_capped_simplex(y, 4.0), y)
    assert np.all(fz.project_capped_simplex(x, 0.0) == 0.0)


def test_proportional_projection_keeps_ratios():
    y = fz.project_capped_proportional(np.array([2.0, 4.0, 6.0]), 6.0)
    np.testing.assert_allclose(y, [1.0, 2.0, 3.0])


# ----------------------------------------------------------------------- power
def test_power_constraint_enforced_and_ratio_kept():
    env, pr = make()
    a = base_action(env)
    a["p_comm"][:] = 1.5 * env.p.radio.P_max_w
    a["p_sens"][:] = 0.5 * env.p.radio.P_max_w
    out, rep = pr.project(a, env.gamma_bar)
    assert np.all(out["p_comm"] + out["p_sens"] <= env.p.radio.P_max_w)
    np.testing.assert_allclose(out["p_comm"] / out["p_sens"], 3.0)
    assert rep["power_scaled"] == env.p.n_amm


def test_feasible_power_untouched():
    env, pr = make()
    a = base_action(env)
    out, rep = pr.project(a, env.gamma_bar)
    np.testing.assert_allclose(out["p_comm"], a["p_comm"])
    assert rep["power_scaled"] == 0


# -------------------------------------------------------------------- bandwidth
@pytest.mark.parametrize("mode", ["simplex", "proportional"])
def test_bandwidth_constraint_enforced(mode):
    env, pr = make(projection=mode)
    a = base_action(env)
    a["b_comm"][:] = env.p.radio.B_ul_max_hz
    a["b_sens"][:] = 0.5 * env.p.radio.B_ul_max_hz
    out, rep = pr.project(a, env.gamma_bar)
    assert (out["b_comm"] + out["b_sens"]).sum() <= env.p.radio.B_ul_max_hz
    assert np.all(out["b_comm"] >= 0) and np.all(out["b_sens"] >= 0)
    assert rep["bandwidth_projected"] == 1


def test_bandwidth_split_ratio_inside_an_amm_is_preserved():
    env, pr = make(projection="proportional")
    a = base_action(env)
    a["b_comm"][:] = 3.0 * env.p.radio.B_ul_max_hz
    a["b_sens"][:] = 1.0 * env.p.radio.B_ul_max_hz
    out, _ = pr.project(a, env.gamma_bar)
    np.testing.assert_allclose(out["b_comm"] / out["b_sens"], 3.0)


# -------------------------------------------------------------------------- MEC
def test_mec_total_capacity_enforced():
    env, pr = make()
    a = base_action(env)
    a["f_mec"][:] = env.p.compute.F_total_flops
    a["f_mec_gen"][:] = env.p.compute.F_total_flops
    out, rep = pr.project(a, env.gamma_bar)
    assert (out["f_mec"] + out["f_mec_gen"]).sum() <= env.p.compute.F_total_flops
    assert rep["mec_projected"] == 1


def test_urllc_reserved_compute_enforced_and_kept_after_total_projection():
    env, pr = make()
    a = base_action(env)
    fu = env.p.compute.F_urllc_flops
    a["f_mec"][:] = [3 * fu] + [0.5 * env.p.compute.F_total_flops] * (env.p.n_amm - 1)
    out, _ = pr.project(a, env.gamma_bar)
    assert out["f_mec"][env.limits.urllc_mask].sum() <= fu
    assert (out["f_mec"] + out["f_mec_gen"]).sum() <= env.p.compute.F_total_flops


# ----------------------------------------------------------------- association
def test_association_limit_keeps_highest_scores():
    env, pr = make()
    a = base_action(env, split=0)
    a["ap"][:] = [0.6, 0.9, 0.8]  # three requested, limit is 2 -> keep scores 0.9 and 0.8
    out, rep = pr.project(a, env.gamma_bar)
    assert np.all(out["ap"].sum(axis=1) <= env.p.radio.max_aps_per_amm)
    assert np.all(out["ap"][:, [1, 2]] == 1.0) and np.all(out["ap"][:, 0] == 0.0)
    assert rep["ap_trimmed"] == env.p.n_amm


def test_association_ties_broken_by_channel_gain():
    env, pr = make()
    a = base_action(env, split=0)
    a["ap"][:] = 1.0  # equal scores on all three APs
    gamma = env.gamma_bar
    out, _ = pr.project(a, gamma)
    for i in range(env.p.n_amm):
        chosen = set(np.flatnonzero(out["ap"][i]))
        assert chosen == set(np.argsort(-gamma[i])[: env.p.radio.max_aps_per_amm])


def test_offloader_without_ap_gets_best_scored_one_local_stays_empty():
    env, pr = make()
    a = base_action(env, split=0)
    a["ap"][:] = [0.1, 0.4, 0.2]  # nothing above the 0.5 threshold
    a["split"][-1] = env.p.n_layers
    out, rep = pr.project(a, env.gamma_bar)
    assert np.all(out["ap"][:-1, 1] == 1.0) and np.all(out["ap"][:-1].sum(axis=1) == 1.0)
    assert out["ap"][-1].sum() == 0.0
    assert rep["ap_assigned"] == env.p.n_amm - 1


def test_output_association_is_binary():
    env, pr = make()
    out, _ = pr.project(wild_action(env, np.random.default_rng(1)), env.gamma_bar)
    assert set(np.unique(out["ap"])) <= {0.0, 1.0}


# -------------------------------------------------------------------- fronthaul
def _all_raw_on_ap0(env):
    a = base_action(env, split=0)
    a["c"][:] = 1.0
    a["ap"][:] = 0.0
    a["ap"][:, 0] = 1.0
    a["r"][:] = 5.0
    a["f_mec"][:] = env.p.compute.F_total_flops / (4 * env.p.n_amm)
    return a


def test_fronthaul_overload_removed_and_users_reassigned():
    env, pr = make({"N_AMM": 10, "M_AP": 3})
    out, rep = pr.project(_all_raw_on_ap0(env), env.gamma_bar)
    d = env.profile.tx_bits(out["split"], out["c"])
    load = (out["ap"] * d[:, None]).sum(axis=0)
    assert np.all(load <= env.p.radio.fronthaul_capacity_bits)
    assert rep["fh_removed"] > 0 and rep["fh_reassigned"] > 0


def test_fronthaul_removes_weakest_link_first():
    env, pr = make({"N_AMM": 10, "M_AP": 3})
    gamma = env.gamma_bar
    out, _ = pr.project(_all_raw_on_ap0(env), gamma)
    stayed = [i for i in range(10) if out["split"][i] < env.p.n_layers and out["ap"][i, 0] == 1.0]
    left = [i for i in range(10) if out["ap"][i, 0] == 0.0]
    assert stayed and left
    assert min(gamma[i, 0] for i in stayed) >= max(gamma[i, 0] for i in left) - 1e-18


def test_fronthaul_with_single_ap_falls_back_to_local():
    env, pr = make({"N_AMM": 10, "M_AP": 1})
    out, rep = pr.project(_all_raw_on_ap0(env), env.gamma_bar)
    d = env.profile.tx_bits(out["split"], out["c"])
    assert (out["ap"][:, 0] * d).sum() <= env.p.radio.fronthaul_capacity_bits
    assert rep["fh_fallback"] > 0 and np.any(out["split"] == env.p.n_layers)


# --------------------------------------------------------------- closed forms
def _md1_time(t1, k, r):
    rho = r * k
    return t1 + k + rho * k / (2.0 * (1.0 - rho))


@pytest.mark.parametrize("t1,k", [(0.01, 0.02), (0.05, 0.05), (0.02, 0.2), (0.08, 0.01), (0.0, 0.1)])
def test_max_feasible_rate_is_tight(t1, k):
    r = fz.max_feasible_rate(t1, k, np.inf, 0.0)
    assert _md1_time(t1, k, r) == pytest.approx(1.0 / r, rel=1e-9)  # deadline met with equality
    r2 = r * 1.001
    if r2 * k < 1.0:
        assert _md1_time(t1, k, r2) > 1.0 / r2  # any larger rate misses the deadline


def test_max_feasible_rate_local_is_inverse_latency_and_respects_rho_margin():
    assert fz.max_feasible_rate(0.04, 0.0, np.inf, 0.05) == pytest.approx(25.0)
    r = fz.max_feasible_rate(0.001, 0.2, np.inf, 0.05)
    assert r * 0.2 <= 0.95 + 1e-12


@pytest.mark.parametrize("t1,r", [(0.01, 5.0), (0.05, 10.0), (0.02, 30.0)])
def test_max_remote_time_is_tight(t1, r):
    k = fz.max_remote_time(t1, r, 0.0)
    assert _md1_time(t1, k, r) == pytest.approx(1.0 / r, rel=1e-9)
    assert fz.max_remote_time(1.0 / r + 0.01, r, 0.0) is None


def test_queue_delay_function_agrees_with_closed_form():
    """The canonical Eq. (8) implementation must match the closed form used here."""
    r, c_rem, f = 8.0, 5e8, 6e9
    k = c_rem / f
    rho = latency.mec_utilization(np.array([r]), np.array([c_rem]), np.array([f]), np.array([True]), 1e-9)
    q = latency.mec_queue_delay(rho, np.array([c_rem]), np.array([f]), np.array([True]), 10.0, 1e-9)[0]
    assert _md1_time(0.0, k, r) - k == pytest.approx(q)


# ---------------------------------------------------------------- latency repair
def _nominal(pr, env, out, i):
    t1, k = pr._t1_k(out, i, int(out["split"][i]), out["f_loc"][i], out["f_mec"][i],
                     out["rho_gen"][i], out["ap"][i], env.gamma_bar)
    return t1, k


def test_local_amm_frame_rate_reduced_to_local_capacity():
    env, pr = make()
    a = base_action(env)
    a["f_loc"][:] = 1.0e9  # local latency 1e9 FLOPs / (8 * 1e9) = 0.125 s -> r <= 8
    a["r"][:] = 30.0
    out, rep = pr.project(a, env.gamma_bar)
    assert np.all(out["split"] == env.p.n_layers)
    np.testing.assert_allclose(out["r"], 8.0)
    np.testing.assert_allclose(out["f_loc"], 1.0e9)  # rate repaired first, frequency untouched
    assert rep["rate_reduced"] == env.p.n_amm


def test_offloader_rate_reduced_to_meet_deadline_and_queue():
    env, pr = make()
    a = base_action(env, split=0)
    a["c"][:] = 0.3
    a["r"][:] = 30.0
    a["f_mec"][:] = 4.0e10  # rho = 30 * 1e9 / 4e10 = 0.75 at r = 30 -> deadline/queue bind
    out, rep = pr.project(a, env.gamma_bar)
    assert rep["rate_reduced"] >= 1
    for i in range(env.p.n_amm):
        t1, k = _nominal(pr, env, out, i)
        assert _md1_time(t1, k, out["r"][i]) <= 1.0 / out["r"][i] * (1 + 1e-9)
        assert out["r"][i] * k <= 1.0 - pr.rho_margin + 1e-9


def test_unstable_queue_is_repaired_by_mec_boost_when_spare_capacity_exists():
    env, pr = make()
    a = base_action(env, split=0)
    a["c"][:] = 0.3
    a["f_mec"][:] = 2.0e9  # K = 0.5 s: infeasible even at r_min, but MEC is mostly free
    a["f_mec_gen"][:] = 1.0e9
    out, rep = pr.project(a, env.gamma_bar)
    assert rep["mec_boosted"] >= 1 and np.all(out["split"] == 0)
    assert np.all(out["f_mec"] > a["f_mec"])
    assert (out["f_mec"] + out["f_mec_gen"]).sum() <= env.p.compute.F_total_flops
    assert pr.is_feasible(out, env.gamma_bar)


def test_zero_mec_with_no_spare_capacity_changes_split_or_goes_local():
    env, pr = make()
    n, F = env.p.n_amm, env.p.compute.F_total_flops
    a = base_action(env, split=0)
    a["c"][:] = 0.3
    a["f_mec"][:] = 4.0e9                        # K = 0.25 s at s = 0: no feasible rate
    a["f_mec_gen"][:] = (F - n * 4.0e9 - 1e6) / n  # leaves ~1e6 FLOP/s spare: no boost possible
    out, rep = pr.project(a, env.gamma_bar)
    assert rep["split_changed"] + rep["fallback_local"] >= 1
    assert np.all(out["split"] > 0)  # raw offload cannot be repaired with these resources
    assert pr.is_feasible(out, env.gamma_bar)


def test_generative_switched_off_when_it_has_no_compute():
    env, pr = make()
    a = base_action(env, split=0)
    a["c"][:] = 0.3
    a["rho_gen"][:] = 0.8
    a["f_mec_gen"][:] = 0.0  # reconstruction asked for, but no compute allocated
    out, rep = pr.project(a, env.gamma_bar)
    assert np.all(out["rho_gen"] == 0.0) and rep["gen_off"] >= 1
    assert pr.is_feasible(out, env.gamma_bar)


# ---------------------------------------------------------------------- fallback
def test_predefined_local_fallback_when_no_offload_is_possible():
    env, pr = make()
    a = base_action(env, split=0)
    a["b_comm"][0] = 0.0
    a["p_comm"][0] = 0.0  # AMM 0 cannot transmit at all
    out, rep = pr.project(a, env.gamma_bar)
    L = env.p.n_layers
    assert out["split"][0] == L and rep["fallback_local"] >= 1
    assert out["ap"][0].sum() == 0 and out["f_mec"][0] == 0 and out["f_mec_gen"][0] == 0
    assert out["f_loc"][0] == env.p.compute.f_loc_max_hz and out["rho_gen"][0] == 0
    cap = 1.0 / (env.profile.local_workload(np.array([L]))[0] / (env.p.compute.eta_loc * env.p.compute.f_loc_max_hz))
    assert out["r"][0] <= cap + 1e-12
    assert out["p_sens"][0] == a["p_sens"][0] and out["b_sens"][0] == a["b_sens"][0]  # sensing kept


def test_projector_rejects_config_without_a_feasible_fallback():
    with pytest.raises(ValueError):
        make(env_overrides={"compute": {"f_loc_max_hz": 0.5e9}})


def test_generative_zeroed_for_local_split_and_flag_can_disable_it():
    env, pr = make()
    a = base_action(env)
    a["rho_gen"][:] = 1.0
    assert np.all(pr.project(a, env.gamma_bar)[0]["rho_gen"] == 0.0)
    env2, pr2 = make(zero_gen_when_local=False)
    assert np.all(pr2.project(a, env2.gamma_bar)[0]["rho_gen"] == 1.0)


# ------------------------------------------------------------------ input checks
def test_invalid_inputs_rejected():
    env, pr = make()
    a = base_action(env)
    with pytest.raises(ValueError):
        pr.project({**a, "r": np.full(env.p.n_amm, np.nan)}, env.gamma_bar)
    with pytest.raises(ValueError):
        pr.project({**a, "c": np.ones(env.p.n_amm + 1)}, env.gamma_bar)
    with pytest.raises(KeyError):
        pr.project({k: v for k, v in a.items() if k != "c"}, env.gamma_bar)
    with pytest.raises(ValueError):
        pr.project(a, np.ones((env.p.n_amm + 1, env.p.n_ap)))


def test_is_feasible_rejects_invalid_split_instead_of_crashing():
    env, pr = make()
    a = base_action(env)
    a["split"] = np.full(env.p.n_amm, env.p.n_layers + 2)
    assert pr.is_feasible(a, env.gamma_bar) is False
    a["split"] = np.full(env.p.n_amm, 1.5)
    assert pr.is_feasible(a, env.gamma_bar) is False


def test_split_is_rounded_and_clipped_by_the_projector():
    env, pr = make()
    a = base_action(env, split=2)
    a["split"] = np.array([-3.0, 2.4, 9.0] + [2.0] * (env.p.n_amm - 3))[: env.p.n_amm]
    out, _ = pr.project(a, env.gamma_bar)
    assert np.all((out["split"] >= 0) & (out["split"] <= env.p.n_layers))


# ------------------------------------------------------------------- the gate
@pytest.mark.parametrize("n_amm,m_ap", [(2, 2), (3, 3), (5, 5), (10, 10), (10, 2), (2, 10), (4, 1)])
@pytest.mark.parametrize("mode", ["simplex", "proportional"])
def test_gate_projection_of_invalid_actions_is_feasible_and_idempotent(n_amm, m_ap, mode):
    """For deliberately invalid actions, is_feasible(project(raw)) must hold, project must be
    idempotent, and the environment must report no structural violation when it is executed."""
    env, pr = make({"N_AMM": n_amm, "M_AP": m_ap}, projection=mode)
    rng = np.random.default_rng(100 * n_amm + m_ap)
    n_invalid = 0
    for _ in range(60):
        raw = wild_action(env, rng)
        n_invalid += not pr.is_feasible(raw, env.gamma_bar)
        out, _ = pr.project(raw, env.gamma_bar)
        assert pr.is_feasible(out, env.gamma_bar)
        again, rep2 = pr.project(out, env.gamma_bar)
        for key in ACTION_KEYS:
            np.testing.assert_allclose(again[key], out[key], rtol=1e-9, atol=1e-9, err_msg=key)
        _, _, _, _, info = env.step(out)
        v = info["violations"]
        for name in ("domain", "radio_power", "association", "no_ap_offload", "fronthaul", "queue_stability"):
            assert np.all(v[name] <= 1e-12), name
        for name in ("radio_bw_ul", "radio_bw_dl", "mec_capacity", "mec_urllc"):
            assert v[name] <= 1e-12, name
        assert np.all(np.isfinite(info["latency"]))
        if env._t >= env.p.steps_per_episode:
            env.reset(seed=1)
    assert n_invalid == 60  # the raw actions really were infeasible (the test is not vacuous)


def test_sampler_actions_projected_and_executed_stay_finite():
    env, pr = make()
    for _ in range(100):
        raw = env.sample_feasible_action()
        gamma = env.gamma_bar  # gains at decision time (env.step advances the channel)
        out, _ = pr.project(raw, gamma)
        assert pr.is_feasible(out, gamma)
        _, _, _, truncated, info = env.step(out)
        assert np.all(np.isfinite(info["latency"])) and np.all(np.isfinite(info["energy"]))
        if truncated:
            env.reset(seed=2)


def test_projection_leaves_a_feasible_action_unchanged():
    env, pr = make()
    out, _ = pr.project(env.sample_feasible_action(), env.gamma_bar)
    again, rep = pr.project(out, env.gamma_bar)
    assert sum(rep.values()) == 0
    for key in ACTION_KEYS:
        np.testing.assert_array_equal(again[key], out[key])


def test_projection_reduces_realised_c5_misses_versus_unprojected_actions():
    """Nominal repair should help the realised deadline too (it cannot remove fading risk)."""
    def misses(project):
        env, pr = make()
        env.reset(seed=11)
        total = 0.0
        for _ in range(100):
            raw = env.sample_feasible_action()
            act = pr.project(raw, env.gamma_bar)[0] if project else raw
            info = env.step(act)[4]
            total += np.sum(info["violations"]["feasibility"] > 0)
            if env._t >= env.p.steps_per_episode:
                env.reset(seed=12)
        return total

    assert misses(True) < misses(False)


def test_deadline_feasibility_already_implies_queue_stability():
    """If T <= 1/r holds under M/D/1, then rho <= 2 - sqrt(2) ~ 0.586 < 1 (worst case T1 = 0).

    So the paper's rho < 1 requirement (C11) is implied by the repaired deadline, and the
    rho margin in the projector is a safety net that never has to bind for small margins.
    """
    rng = np.random.default_rng(0)
    for _ in range(2000):
        t1, k = rng.uniform(0.0, 0.1), rng.uniform(1e-4, 0.3)
        r = fz.max_feasible_rate(t1, k, np.inf, 0.0)
        assert r * k <= 2.0 - np.sqrt(2.0) + 1e-9
