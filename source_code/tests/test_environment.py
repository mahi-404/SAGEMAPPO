"""Environment API, determinism, utility equations and the Phase-1 gate."""

import numpy as np
import pytest

from environment import utility
from environment.sage_env import CONTINUOUS_ORDER, SAGESplitEnv
from utils.config import load_config


def make_env(system=None, **sections):
    overrides = {}
    if system:
        overrides["system"] = system
    if sections:
        overrides.update(sections)
    return SAGESplitEnv.from_config(load_config(overrides=overrides or None))


# ----------------------------------------------------------------- API -------
def test_reset_step_api_and_shapes():
    env = make_env()
    state = env.reset(seed=42)
    assert state["global"].shape == (env.global_dim,)
    assert state["local"].shape == (env.p.n_amm, env.obs_dim)
    nxt, reward, terminated, truncated, info = env.step(env.sample_feasible_action())
    assert nxt["local"].shape == state["local"].shape
    assert isinstance(reward, float) and terminated is False and truncated is False
    assert isinstance(info, dict)


def test_global_layout_sums_to_global_dim():
    env = make_env()
    assert sum(size for _, size in env.global_layout) == env.global_dim


def test_step_before_reset_raises():
    with pytest.raises(RuntimeError):
        make_env().step({})


def test_truncation_at_episode_end():
    env = make_env(training={"STEPS_PER_EPISODE": 5})
    env.reset(seed=0)
    flags = [env.step(env.sample_feasible_action())[3] for _ in range(5)]
    assert flags == [False] * 4 + [True]
    with pytest.raises(RuntimeError):
        env.step(env.sample_feasible_action())


def test_same_seed_is_deterministic_and_different_seed_differs():
    def run(seed):
        env = make_env()
        env.reset(seed=seed)
        return [env.step(env.sample_feasible_action())[1] for _ in range(10)]

    assert run(42) == run(42)
    assert run(42) != run(43)


@pytest.mark.parametrize("n_amm,m_ap", [(2, 2), (3, 3), (5, 5), (10, 10)])
def test_scalability_configurations_run(n_amm, m_ap):
    env = make_env({"N_AMM": n_amm, "M_AP": m_ap})
    env.reset(seed=0)
    for _ in range(5):
        _, reward, _, _, info = env.step(env.sample_feasible_action())
        assert np.isfinite(reward) and info["latency"].shape == (n_amm,)


# ------------------------------------------------------------- action checks --
def test_invalid_actions_rejected():
    env = make_env()
    env.reset(seed=0)
    base = env.sample_feasible_action()
    bad_split = {**base, "split": np.full(env.p.n_amm, env.p.n_layers + 1)}
    with pytest.raises(ValueError):
        env.step(bad_split)
    with pytest.raises(ValueError):
        env.step({**base, "c": np.ones(env.p.n_amm + 1)})
    with pytest.raises(ValueError):
        env.step({**base, "r": np.full(env.p.n_amm, np.nan)})
    with pytest.raises(KeyError):
        env.step({k: v for k, v in base.items() if k != "c"})


def test_normalized_mapping_eqs_42_to_44():
    env = make_env()
    n = env.p.n_amm
    rd, cp = env.p.radio, env.p.compute
    lo = env.normalized_to_physical(np.zeros(n, int), np.ones((n, env.p.n_ap)), np.zeros((n, 10)))
    hi = env.normalized_to_physical(np.zeros(n, int), np.ones((n, env.p.n_ap)), np.ones((n, 10)))
    assert np.all(lo["c"] == rd.c_min) and np.all(hi["c"] == 1.0)
    assert np.all(lo["r"] == rd.r_min) and np.all(hi["r"] == rd.r_max)
    assert np.all(lo["f_loc"] == cp.f_loc_min_hz) and np.all(hi["f_loc"] == cp.f_loc_max_hz)
    assert np.all(lo["rho_gen"] == 0.0) and np.all(hi["rho_gen"] == 1.0)
    assert len(CONTINUOUS_ORDER) == 10
    with pytest.raises(ValueError):
        env.normalized_to_physical(np.zeros(n, int), np.ones((n, env.p.n_ap)), np.zeros((n, 3)))


def test_params_validation():
    with pytest.raises(ValueError):
        make_env({"DNN_LAYERS": 5})  # w_flops / d_bits / xi sized for L = 4


# ------------------------------------------------------- split convention ----
def test_split_convention_end_to_end():
    env = make_env()
    env.reset(seed=3)
    n, L = env.p.n_amm, env.p.n_layers
    a_raw = env.sample_feasible_action()
    a_raw["split"] = np.zeros(n, int)
    info_raw = env.step(a_raw)[4]
    assert np.all(info_raw["latency_components"]["local"] == 0.0)  # nothing runs on-device
    np.testing.assert_allclose(info_raw["tx_bits"], env.p.compute.d_bits[0] * a_raw["c"])

    a_loc = env.sample_feasible_action()
    a_loc["split"] = np.full(n, L)
    info_loc = env.step(a_loc)[4]
    assert np.all(info_loc["tx_bits"] == 0.0)
    for key in ("uplink", "gen", "remote", "downlink", "queue"):
        assert np.all(info_loc["latency_components"][key] == 0.0)
    assert np.all(info_loc["energy_components"]["comm"] == 0.0)
    assert np.all(info_loc["rho_queue"] == 0.0)


# ---------------------------------------------------------------- utility ----
def test_fidelity_eqs_10_11_and_risk_eq_12():
    xi = np.array([1.0, 0.9, 0.8, 0.9, 1.0])
    s, c, rho = np.array([0, 2]), np.array([0.5, 0.8]), np.array([0.0, 0.5])
    base = np.array([[0.9], [0.95]])
    split = utility.fidelity_split(s, c, base, 3.0, 1.0, xi)
    np.testing.assert_allclose(split[:, 0], base[:, 0] * (1 - np.exp(-3.0 * c * xi[s])))
    gen = utility.fidelity_generative(split, rho, c, 0.4)
    np.testing.assert_allclose(gen[:, 0], split[:, 0] * (1 + 0.4 * rho * (1 - c)))
    zeta = np.array([[0.6], [0.5]])
    np.testing.assert_allclose(utility.hallucination_risk(rho, c, zeta)[:, 0], rho * (1 - c) * zeta[:, 0])


def test_iou_eq13_and_utility_eq14():
    v_hat, sigma = np.array([[1.0, 2.0]]), np.array([0.1])
    r, T = np.array([10.0]), np.array([0.05])
    w, h = np.array([[0.5, 0.4]]), np.array([[1.0, 1.0]])
    iou = utility.tracking_iou(v_hat, sigma, r, T, w, h, 3.0, 1e-9)
    disp = (np.abs(v_hat) + 3.0 * 0.1) * (1 / 10.0 + 0.05)
    np.testing.assert_allclose(iou, np.maximum(0.0, 1 - disp / np.minimum(w, h)))
    assert np.all(iou >= 0.0) and np.all(iou <= 1.0)
    phi, wt, al, aoi = np.array([[0.8, 0.6]]), np.array([[3.0, 1.0]]), np.array([[1.0, 0.3]]), np.array([0.5])
    u = utility.mission_utility(wt, phi, iou, al, aoi)
    np.testing.assert_allclose(u[0], np.sum(wt * phi * iou * np.exp(-al * 0.5)))


def test_utility_decreases_with_age():
    ones = np.ones((1, 3))
    fresh = utility.mission_utility(ones, ones, ones, ones, np.array([0.1]))
    stale = utility.mission_utility(ones, ones, ones, ones, np.array([2.0]))
    assert stale[0] < fresh[0]


def test_virtual_queue_hook_reaches_the_state():
    env = make_env()
    env.reset(seed=0)
    env.set_virtual_queues(np.full(env.p.n_amm, 5.0), np.full(env.p.n_amm, 7.0))
    nxt = env.step(env.sample_feasible_action())[0]
    # queues are injected externally, so the environment must not overwrite them
    np.testing.assert_allclose(nxt["local"][:, env.p.n_ap + 1], 5.0)
    np.testing.assert_allclose(nxt["local"][:, env.p.n_ap + 2], 7.0)


# ------------------------------------------------------------ Phase-1 gate ---
def test_gate_100_random_feasible_steps_are_finite():
    env = make_env()
    env.reset(seed=42)
    for _ in range(100):
        state, reward, _, truncated, info = env.step(env.sample_feasible_action())
        assert np.isfinite(reward)
        assert np.all(np.isfinite(state["global"])) and np.all(np.isfinite(state["local"]))
        for key in ("utility", "energy", "latency", "aoi_next", "rate_ul", "iou", "phi", "h_th", "h_max"):
            assert np.all(np.isfinite(info[key])), key
        assert np.all(info["latency"] > 0) and np.all(info["energy"] > 0)
        assert np.all(info["aoi_next"] >= 0)
        if truncated:
            break


def test_aoi_follows_recursion_inside_environment():
    env = make_env()
    env.reset(seed=5)
    for _ in range(10):
        info = env.step(env.sample_feasible_action())[4]
        succ = info["delivery_success"]
        expected = (info["aoi"] + env.p.mission.slot_duration_s) * (1 - succ) + info["latency"] * succ
        np.testing.assert_allclose(info["aoi_next"], expected)
