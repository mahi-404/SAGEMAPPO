"""Phase 2: Lyapunov queues, Lyapunov reward, dual variables and the SAGE reward."""

import numpy as np
import pytest

from algorithms import lyapunov, primal_dual
from algorithms.lyapunov import VirtualQueues
from algorithms.primal_dual import CONSTRAINT_KEYS, DualVariables
from environment.sage_env import SAGESplitEnv
from utils.config import load_config

BUDGET, AOI_MAX = 4.0, 0.5


def make_duals(eta=0.1, tol=1e-3, init=0.0):
    return DualVariables(eta, {k: tol for k in CONSTRAINT_KEYS}, {k: init for k in CONSTRAINT_KEYS})


def zeros_g(**kw):
    g = {k: 0.0 for k in CONSTRAINT_KEYS}
    g.update(kw)
    return g


# ------------------------------------------------------------ queues ---------
def test_queue_updates_match_eqs_19_20():
    q = lyapunov.update_energy_queue(np.array([1.0, 0.0]), np.array([6.0, 1.0]), BUDGET)
    np.testing.assert_allclose(q, [3.0, 0.0])
    qa = lyapunov.update_aoi_queue(np.array([0.2, 0.0]), np.array([1.0, 0.1]), AOI_MAX)
    np.testing.assert_allclose(qa, [0.7, 0.0])


def test_queues_never_negative():
    rng = np.random.default_rng(0)
    q = VirtualQueues(3, BUDGET, AOI_MAX)
    for _ in range(500):
        q.update(rng.uniform(0.0, 8.0, 3), rng.uniform(0.0, 2.0, 3))
        assert np.all(q.q_energy >= 0) and np.all(q.q_aoi >= 0)


def test_queue_grows_when_deficit_persists():
    q = VirtualQueues(1, BUDGET, AOI_MAX)
    history = []
    for _ in range(10):
        q.update(np.array([6.0]), np.array([1.5]))  # E > budget, AoI > limit every slot
        history.append((q.q_energy[0], q.q_aoi[0]))
    energy, aoi = zip(*history)
    assert np.all(np.diff(energy) > 0) and np.all(np.diff(aoi) > 0)
    assert energy[-1] == pytest.approx(10 * (6.0 - BUDGET))  # linear growth by the deficit
    assert aoi[-1] == pytest.approx(10 * (1.5 - AOI_MAX))


def test_queue_drains_and_stops_growing_when_constraint_satisfied():
    q = VirtualQueues(1, BUDGET, AOI_MAX)
    for _ in range(5):
        q.update(np.array([6.0]), np.array([1.5]))
    peak = q.q_energy[0]
    prev = peak
    for _ in range(20):
        q.update(np.array([3.0]), np.array([0.2]))  # satisfied: E < budget, AoI < limit
        assert q.q_energy[0] <= prev
        prev = q.q_energy[0]
    assert q.q_energy[0] == 0.0 and q.q_aoi[0] == 0.0  # floor at zero, no negative backlog


def test_queue_at_exact_budget_does_not_grow():
    q = VirtualQueues(1, BUDGET, AOI_MAX)
    q.update(np.array([BUDGET]), np.array([AOI_MAX]))
    assert q.q_energy[0] == 0.0 and q.q_aoi[0] == 0.0


def test_lyapunov_function_eq21():
    qe, qa = np.array([1.0, 2.0]), np.array([3.0, 0.0])
    assert lyapunov.lyapunov_function(qe, qa) == pytest.approx(0.5 * (1 + 4 + 9 + 0))
    assert lyapunov.lyapunov_function(np.zeros(2), np.zeros(2)) == 0.0


def test_drift_bound_holds_for_random_sequences():
    """One-slot drift identity bound: L(Q(t+1)) - L(Q(t)) <= B + sum Q (arrival - service)."""
    rng = np.random.default_rng(1)
    q = VirtualQueues(4, BUDGET, AOI_MAX)
    for _ in range(300):
        e, d = rng.uniform(0, 9, 4), rng.uniform(0, 3, 4)
        before, qe, qa = q.value, q.q_energy.copy(), q.q_aoi.copy()
        q.update(e, d)
        drift = q.value - before
        bound = (0.5 * np.sum((e - BUDGET) ** 2 + (d - AOI_MAX) ** 2)
                 + np.sum(qe * (e - BUDGET)) + np.sum(qa * (d - AOI_MAX)))
        assert drift <= bound + 1e-9


# ------------------------------------------------------ Lyapunov reward ------
def _r_l(**over):
    kw = dict(V=100.0, utility=np.array([2.0, 3.0]), energy_j=np.array([5.0, 3.0]),
              q_energy=np.array([1.0, 2.0]), q_aoi=np.array([0.5, 0.0]),
              aoi_s=np.array([1.0, 0.2]), omega_E=0.05, energy_budget_j=BUDGET, aoi_max_s=AOI_MAX)
    kw.update(over)
    return lyapunov.lyapunov_reward(**kw)


def test_lyapunov_reward_matches_eq23():
    r, parts = _r_l()
    utility_term = 100.0 * ((2.0 - 0.05 * 5.0) + (3.0 - 0.05 * 3.0))
    energy_term = -(1.0 * (5.0 - BUDGET) + 2.0 * (3.0 - BUDGET))
    aoi_term = -(0.5 * (1.0 - AOI_MAX) + 0.0)
    assert parts["utility_term"] == pytest.approx(utility_term)
    assert parts["energy_queue_term"] == pytest.approx(energy_term)
    assert parts["aoi_queue_term"] == pytest.approx(aoi_term)
    assert r == pytest.approx(utility_term + energy_term + aoi_term)


def test_lyapunov_reward_penalises_backlogged_overspend():
    base, _ = _r_l(q_energy=np.zeros(2), q_aoi=np.zeros(2))
    loaded, _ = _r_l(q_energy=np.array([50.0, 50.0]), q_aoi=np.zeros(2),
                     energy_j=np.array([5.0, 5.0]))
    same_e, _ = _r_l(q_energy=np.zeros(2), q_aoi=np.zeros(2), energy_j=np.array([5.0, 5.0]))
    assert loaded < same_e  # with backlog, exceeding the budget costs reward
    assert base == pytest.approx(_r_l(q_energy=np.zeros(2), q_aoi=np.zeros(2))[0])


def test_larger_V_emphasises_utility():
    low, _ = _r_l(V=10.0)
    high, _ = _r_l(V=1000.0)
    assert high > low  # utility term dominates when V grows (utility - omega*E > 0 here)


def test_V_must_be_positive():
    with pytest.raises(ValueError):
        _r_l(V=0.0)


# ------------------------------------------------------ dual variables -------
def test_dual_increases_under_repeated_violation():
    duals, history = make_duals(), []
    for _ in range(20):
        history.append(duals.update(zeros_g(url=0.5, risk=0.2)))
    for key, g in (("url", 0.5), ("risk", 0.2)):
        series = [h[key] for h in history]
        assert np.all(np.diff(series) > 0)
        assert series[-1] == pytest.approx(20 * 0.1 * (g - 1e-3))
    assert history[-1]["trk"] == 0.0 and history[-1]["sem"] == 0.0  # satisfied constraints stay 0


def test_dual_never_negative():
    duals = make_duals(init=0.05)
    # Eq. (35): with G = 0 each multiplier shrinks by eta * tol = 1e-4 per slot, so it
    # needs 0.05 / 1e-4 = 500 slots to reach the zero floor (50 slots is not enough).
    for _ in range(600):
        duals.update(zeros_g())
        assert all(v >= 0.0 for v in duals.values.values())
    assert all(v == 0.0 for v in duals.values.values())


def test_dual_stops_growing_when_violation_at_tolerance_and_decays_below():
    duals = make_duals(init=1.0)
    before = dict(duals.values)
    duals.update({k: 1e-3 for k in CONSTRAINT_KEYS})  # G_hat == tolerance
    assert duals.values == pytest.approx(before)
    duals.update(zeros_g())
    assert all(duals.values[k] < before[k] for k in CONSTRAINT_KEYS)


def test_dual_validation():
    with pytest.raises(ValueError):
        make_duals(init=-0.1)
    with pytest.raises(ValueError):
        DualVariables(0.1, {"url": 1e-3}, {k: 0.0 for k in CONSTRAINT_KEYS})
    with pytest.raises(FloatingPointError):
        make_duals().update(zeros_g(url=float("nan")))


def test_dual_json_roundtrip(tmp_path):
    duals = make_duals()
    duals.update(zeros_g(url=0.4, sem=0.1))
    duals.save(tmp_path / "dual_variables.json")
    loaded = DualVariables.load(tmp_path / "dual_variables.json")
    assert loaded.values == duals.values and loaded.eta_lambda == duals.eta_lambda


def test_duals_from_config():
    duals = DualVariables.from_config(load_config())
    assert set(duals.values) == set(CONSTRAINT_KEYS) and all(v == 0.0 for v in duals.values.values())


def test_batch_average():
    avg = primal_dual.batch_average([zeros_g(url=1.0), zeros_g(url=3.0, risk=2.0)])
    assert avg == {"url": 2.0, "trk": 0.0, "sem": 0.0, "risk": 1.0}
    with pytest.raises(ValueError):
        primal_dual.batch_average([])


# ------------------------------------------------------- SAGE reward ---------
def test_sage_reward_with_zero_duals_equals_lyapunov_reward():
    r, pen = primal_dual.sage_reward(123.0, make_duals(), zeros_g(url=5.0, trk=2.0))
    assert r == 123.0 and all(v == 0.0 for v in pen.values())


def test_sage_reward_matches_eq34():
    duals = make_duals(init=0.0)
    duals.values.update(url=1.0, trk=2.0, sem=3.0, risk=4.0)
    g = {"url": 0.1, "trk": 0.2, "sem": 0.3, "risk": 0.4}
    r, pen = primal_dual.sage_reward(10.0, duals, g)
    assert r == pytest.approx(10.0 - (0.1 + 0.4 + 0.9 + 1.6))
    assert pen["sem"] == pytest.approx(0.9)


@pytest.mark.parametrize("key", CONSTRAINT_KEYS)
def test_sage_reward_decreases_as_violation_increases(key):
    duals = make_duals()
    duals.values.update({k: 2.0 for k in CONSTRAINT_KEYS})
    rewards = [primal_dual.sage_reward(50.0, duals, zeros_g(**{key: g}))[0]
               for g in (0.0, 0.1, 0.5, 1.0)]
    assert np.all(np.diff(rewards) < 0)


def test_larger_multiplier_penalises_the_same_violation_more():
    g = zeros_g(url=0.5)
    low, high = make_duals(), make_duals()
    low.values["url"], high.values["url"] = 1.0, 10.0
    assert primal_dual.sage_reward(0.0, high, g)[0] < primal_dual.sage_reward(0.0, low, g)[0]


# ----------------------------------------- synthetic gate + env integration --
def test_gate_synthetic_violation_sequence():
    """Violation for 30 slots, then satisfaction: queues and multipliers must follow."""
    q, duals = VirtualQueues(2, BUDGET, AOI_MAX), make_duals(eta=0.2)
    trace = []
    # 30 violating slots build Q^Delta = 30*(1.2-0.5) = 21; recovery drains 0.4/slot -> needs 53 slots
    for t in range(90):
        violating = t < 30
        q.update(np.full(2, 6.0 if violating else 2.0), np.full(2, 1.2 if violating else 0.1))
        duals.update(zeros_g(url=0.3 if violating else 0.0, trk=0.2 if violating else 0.0))
        trace.append((q.q_energy[0], q.q_aoi[0], duals.values["url"], duals.values["trk"]))
    qe, qa, lu, lt = map(np.array, zip(*trace))
    assert np.all(np.diff(qe[:30]) > 0) and np.all(np.diff(qa[:30]) > 0)
    assert np.all(np.diff(lu[:30]) > 0) and np.all(np.diff(lt[:30]) > 0)
    assert np.all(np.diff(qe[30:]) <= 0) and qe[-1] == 0.0 and qa[-1] == 0.0
    # decay under Eq. (35) is only eta*tol per slot, so lambda shrinks but cannot reach 0 in 30 slots
    assert np.all(np.diff(lu[30:]) < 0) and 0.0 < lu[-1] < lu[29]
    assert np.all(qe >= 0) and np.all(lu >= 0)


@pytest.mark.parametrize("mode", ["raw", "normalized"])
def test_integration_with_environment(mode):
    cfg = load_config()
    env = SAGESplitEnv.from_config(cfg)
    env.reset(seed=11)
    queues, duals = VirtualQueues.from_env(env), DualVariables.from_config(cfg)
    V, omega = cfg["lyapunov"]["V"], env.p.mission.energy_weight
    batch = []
    for _ in range(40):
        env.set_virtual_queues(queues.q_energy, queues.q_aoi)
        qe_before, qa_before = queues.q_energy.copy(), queues.q_aoi.copy()
        _, _, _, _, info = env.step(env.sample_feasible_action())
        # reward uses Q(t) BEFORE the update (Algorithm 2 order)
        r_l, _ = lyapunov.lyapunov_reward(
            V=V, utility=info["utility"], energy_j=info["energy"], q_energy=qe_before,
            q_aoi=qa_before, aoi_s=info["aoi"], omega_E=omega,
            energy_budget_j=queues.energy_budget_j, aoi_max_s=queues.aoi_max_s)
        g = primal_dual.constraint_costs(info, mode)
        r_sage, _ = primal_dual.sage_reward(r_l, duals, g)
        assert np.isfinite(r_l) and np.isfinite(r_sage)
        batch.append(g)
        queues.update(info["energy"], info["aoi"])
        assert np.all(queues.q_energy >= 0) and np.all(queues.q_aoi >= 0)
    duals.update(primal_dual.batch_average(batch))
    assert all(np.isfinite(v) and v >= 0 for v in duals.values.values())
    assert queues.q_energy.max() > 0  # random actions overspend the 4 W budget
    # the environment state exposes the injected queues (inject the latest Q before stepping)
    env.set_virtual_queues(queues.q_energy, queues.q_aoi)
    state = env.step(env.sample_feasible_action())[0]
    np.testing.assert_allclose(state["local"][:, env.p.n_ap + 1], queues.q_energy)


def test_url_mode_validation_and_semantics():
    env = SAGESplitEnv.from_config(load_config())
    env.reset(seed=3)
    info = env.step(env.sample_feasible_action())[4]
    raw = primal_dual.constraint_costs(info, "raw")["url"]
    norm = primal_dual.constraint_costs(info, "normalized")["url"]
    assert raw == pytest.approx(info["G"]["url"])
    assert norm == pytest.approx(float(np.mean(info["violations"]["url_norm"])))
    assert norm >= 0.0 and raw >= 0.0
    with pytest.raises(ValueError):
        primal_dual.constraint_costs(info, "bogus")
