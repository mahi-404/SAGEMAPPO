"""Phase 6 tests: the complete SAGE-MAPPO loop (Algorithm 2) and the value normaliser."""

import json

import numpy as np
import pytest
import torch

from algorithms.buffer import RolloutBuffer
from algorithms.primal_dual import CONSTRAINT_KEYS, DualVariables
from environment.sage_env import SAGESplitEnv
from models.actor import HybridActor
from models.critic import CentralizedCritic
from models.normalizer import ValueNormalizer
from training.train_sage_mappo import SageMAPPO
from utils.checkpoint import load_model_checkpoint
from utils.config import load_config

CFG = "config/config.yaml"
SLOT = ["observe", "sample_action", "joint_raw_action", "feasibility_projection", "execute",
        "lyapunov_reward", "sage_reward", "store_transition", "update_energy_queue",
        "update_aoi_queue"]
UPDATE = ["gae_returns", "ppo_update", "average_constraint_violations", "update_dual_variables",
          "clear_buffer"]


def cfg_small(horizon=16, steps=8, **ppo):
    p = {"warmup_steps": 8, "minibatch_steps": 8}
    p.update(ppo)
    return load_config(CFG, overrides={"system": {"N_AMM": 2, "M_AP": 2},
                                       "training": {"ROLLOUT_HORIZON": horizon, "STEPS_PER_EPISODE": steps},
                                       "ppo": p})


def make(horizon=16, steps=8, seed=0, trace=None, **ppo):
    return SageMAPPO(cfg_small(horizon, steps, **ppo), seed=seed, trace=trace)


# ------------------------------------------------------------------ ordering (spec Sec. 11)
def test_slot_event_order():
    tr = []
    run = make(trace=tr); run.start()
    run.step_slot()
    assert tr[:len(SLOT)] == SLOT


def test_iteration_order_updates_after_h_transitions():
    tr = []
    run = make(horizon=8, steps=100, trace=tr)
    run.train(1)
    n_slot_events = len(SLOT) * 8
    slot_part = tr[:n_slot_events]
    assert [e for e in slot_part if e == "execute"] == ["execute"] * 8       # exactly H slots first
    assert tr[n_slot_events:] == UPDATE


def test_dual_update_happens_after_ppo_update_and_before_clear():
    tr = []
    make(horizon=8, steps=100, trace=tr).train(1)
    i = {e: tr.index(e) for e in UPDATE}
    assert i["gae_returns"] < i["ppo_update"] < i["average_constraint_violations"] \
        < i["update_dual_variables"] < i["clear_buffer"]


def test_episode_boundary_triggers_environment_reset():
    tr = []
    make(horizon=16, steps=8, trace=tr).train(1)
    assert tr.count("reset_environment") == 2


# ------------------------------------------------------------------ rewards and queues
def run_one_slot(run):
    """Run one slot while capturing env.step's info and the queues before/after."""
    captured = {}
    orig = run.env.step

    def spy(action):
        out = orig(action)
        captured["info"] = out[4]
        captured["state_len"] = len(out[0]["global"])
        return out
    run.env.step = spy
    q0 = (run.queues.q_energy.copy(), run.queues.q_aoi.copy())
    lam = dict(run.duals.values)
    run.step_slot()
    run.env.step = orig
    return captured["info"], q0, lam


def test_reward_is_eq23_with_queues_before_update_minus_dual_penalty():
    run = make(); run.start()
    # make the queues and duals non-trivial
    run.queues.q_energy = np.array([3.0, 1.0]); run.queues.q_aoi = np.array([0.5, 2.0])
    run.duals.values = {"url": 0.3, "trk": 1.0, "sem": 0.2, "risk": 2.0}
    info, (qe, qa), lam = run_one_slot(run)
    kw = run.reward_kw
    r_l = (kw["V"] * np.sum(info["utility"] - kw["omega_E"] * info["energy"])
           - np.sum(qe * (info["energy"] - kw["energy_budget_j"]))
           - np.sum(qa * (info["aoi"] - kw["aoi_max_s"])))
    from algorithms.primal_dual import constraint_costs
    costs = constraint_costs(info, run.url_mode)
    expected = r_l - sum(lam[k] * costs[k] for k in CONSTRAINT_KEYS)
    assert run.buffer.reward[0] == pytest.approx(expected, rel=1e-9)
    assert run.history == [] and run._slot_log[0]["r_lyapunov"] == pytest.approx(r_l, rel=1e-9)


def test_queues_follow_eqs_19_20_after_reward():
    run = make(); run.start()
    run.queues.q_energy = np.array([0.2, 5.0]); run.queues.q_aoi = np.array([0.0, 1.0])
    info, (qe, qa), _ = run_one_slot(run)
    np.testing.assert_allclose(run.queues.q_energy, np.maximum(0, qe + info["energy"] - run.queues.energy_budget_j))
    np.testing.assert_allclose(run.queues.q_aoi, np.maximum(0, qa + info["aoi"] - run.queues.aoi_max_s))
    assert (run.queues.q_energy >= 0).all() and (run.queues.q_aoi >= 0).all()


def test_next_state_stored_contains_updated_queues():
    run = make(); run.start()
    run.queues.q_energy = np.array([4.0, 4.0])
    run.state = run._observe()                     # the actor now observes Q(t) = [4, 4]
    run.step_slot()
    N, M = 2, 2
    off = N * M                                    # channel_gain_db block, then Q_energy (N), Q_aoi (N)
    np.testing.assert_allclose(run.buffer.next_glob[0][off:off + N], run.queues.q_energy, rtol=1e-6)
    np.testing.assert_allclose(run.buffer.next_glob[0][off + N:off + 2 * N], run.queues.q_aoi, rtol=1e-6)
    # ... and the state the actor sees next carries Q(t+1) too
    np.testing.assert_allclose(run.state["global"][off:off + N], run.queues.q_energy, rtol=1e-6)
    # the stored CURRENT state held Q(t)
    np.testing.assert_allclose(run.buffer.glob[0][off:off + N], [4.0, 4.0], rtol=1e-6)


def test_actor_observation_carries_queue_values():
    run = make(); run.start()
    run.queues.q_energy = np.array([7.0, 9.0])
    s = run._observe()
    M = 2                                          # local layout: gain_db (M), aoi, Q_energy, Q_aoi, ...
    np.testing.assert_allclose(s["local"][:, M + 1], [7.0, 9.0])


def test_queues_persist_across_episodes_by_default_and_reset_when_configured():
    run = make(horizon=16, steps=8); run.start()
    for _ in range(8):                                     # exactly one episode; env is reset at its end
        run.step_slot()
    assert run.queues.q_energy.sum() > 0 and run.queues.q_aoi.sum() > 0   # carried over, not zeroed
    carried = run.queues.q_energy.copy()
    c = cfg_small(16, 8); c["lyapunov"]["reset_queues_each_episode"] = True
    run2 = SageMAPPO(c, seed=0); run2.start()
    for _ in range(8):
        run2.step_slot()
    assert (run2.queues.q_energy == 0).all() and (run2.queues.q_aoi == 0).all()
    assert carried is not None


def test_reward_uses_current_dual_values_which_are_constant_within_a_rollout():
    run = make(horizon=8, steps=100)
    run.train(2)
    h = run.history
    assert h[1]["lambda_used_url"] == h[0]["lambda_url"]
    assert all(h[1][f"lambda_used_{k}"] == h[0][f"lambda_{k}"] for k in CONSTRAINT_KEYS)


# ------------------------------------------------------------------ dual updates (Eq. (35))
def test_dual_update_matches_equation_35_from_batch_average():
    run = make(horizon=8, steps=100)
    run.train(3)
    pd = run.cfg["primal_dual"]
    lam = {k: float(pd["lambda_init"][k]) for k in CONSTRAINT_KEYS}
    for row in run.history:
        for k in CONSTRAINT_KEYS:
            lam[k] = max(0.0, lam[k] + pd["eta_lambda"] * (row[f"G_{k}"] - pd["tolerance"][k]))
            assert row[f"lambda_{k}"] == pytest.approx(lam[k], rel=1e-9, abs=1e-12)


def test_batch_average_is_the_mean_over_the_rollout():
    run = make(horizon=8, steps=100)
    run.start()
    run.iteration(0)
    # buffer is cleared after the iteration, so recompute from a fresh rollout
    run.buffer.clear()
    while not run.buffer.full:
        run.step_slot()
    mean_url = run.buffer.costs["url"].mean()
    assert run.buffer.mean_costs()["url"] == pytest.approx(mean_url)


def test_duals_rise_when_violated_and_stay_nonnegative():
    run = make(horizon=8, steps=100)
    run.train(3)
    lam = [r["lambda_url"] for r in run.history]
    assert lam[0] > 0 and lam[-1] >= lam[0] > 0       # G_url ~ 2.9 >> tolerance
    assert all(r[f"lambda_{k}"] >= 0 for r in run.history for k in CONSTRAINT_KEYS)


def test_dual_multiplier_reduces_the_reward():
    a = make(); a.start(); a.duals.values = {k: 0.0 for k in CONSTRAINT_KEYS}; a.step_slot()
    b = make(); b.start(); b.duals.values = {k: 5.0 for k in CONSTRAINT_KEYS}; b.step_slot()
    assert b.buffer.reward[0] < a.buffer.reward[0]


# ------------------------------------------------------------------ full run, outputs
def test_full_run_is_finite_and_writes_all_outputs(tmp_path):
    run = make(horizon=16, steps=8)
    h = run.train(3, tmp_path)
    assert len(h) == 3
    for row in h:
        assert all(np.isfinite(v) for k, v in row.items() if k != "episode_return" or not np.isnan(v))
        assert row["actor_grad_norm"] > 0 and row["critic_grad_norm"] > 0
    for f in ("train_log.csv", "config.yaml", "dual_variables.json",
              "checkpoint/actor.pt", "checkpoint/critic.pt",
              "checkpoint/optimizer_actor.pt", "checkpoint/optimizer_critic.pt"):
        assert (tmp_path / f).exists(), f
    d = DualVariables.load(tmp_path / "dual_variables.json")
    assert d.values == pytest.approx(run.duals.values)
    meta = json.loads((tmp_path / "checkpoint/meta.json").read_text())
    assert meta["iterations"] == 3 and set(meta["duals"]) == set(CONSTRAINT_KEYS)


def test_checkpoint_reproduces_the_policy(tmp_path):
    run = make(); run.train(2, tmp_path)
    a = HybridActor.from_config(run.cfg, run.env.obs_dim)
    c = CentralizedCritic.from_config(run.cfg, run.env.global_dim)
    load_model_checkpoint(tmp_path / "checkpoint", a, c)
    obs = torch.randn(4, run.env.obs_dim)
    assert torch.equal(a(obs, deterministic=True).z, run.actor(obs, deterministic=True).z)
    g = torch.randn(3, run.env.global_dim)
    assert torch.equal(c.value(g), run.critic.value(g))        # value-normaliser state restored too


def test_training_is_reproducible_and_seed_sensitive():
    h1 = make(seed=3).train(2); h2 = make(seed=3).train(2); h3 = make(seed=4).train(2)
    for a, b in zip(h1, h2):
        assert all(a[k] == b[k] or (np.isnan(a[k]) and np.isnan(b[k])) for k in a)
    assert h1[0]["r_lyapunov"] != h3[0]["r_lyapunov"]


def test_resuming_equals_one_long_run():
    a = make(seed=5); a.train(2); a.train(2)
    b = make(seed=5); b.train(4)
    for x, y in zip(a.history, b.history):
        assert x["r_lyapunov"] == y["r_lyapunov"] and x["lambda_url"] == y["lambda_url"]


def test_default_iterations_follow_episodes_times_steps():
    c = cfg_small(16, 8); c["training"]["EPISODES"] = 3
    run = SageMAPPO(c, seed=0)
    assert len(run.train()) == 2                      # ceil(EPISODES*STEPS_PER_EPISODE / H) = ceil(24/16)


def test_invalid_iterations_rejected():
    with pytest.raises(ValueError):
        make().train(0)


# ------------------------------------------------------------------ value normaliser
def test_value_normalizer_identity_before_update_and_inverse_after():
    vn = ValueNormalizer()
    x = torch.tensor([1.0, -2.0, 3.0])
    assert torch.equal(vn.normalize(x), x) and torch.equal(vn.denormalize(x), x)
    vn.update(torch.randn(100) * 50 + 400)
    assert torch.allclose(vn.denormalize(vn.normalize(x)), x, atol=1e-3)


def test_value_normalizer_first_update_matches_batch_statistics():
    vn = ValueNormalizer(0.99)
    b = torch.randn(1000) * 30 + 700
    vn.update(b)
    assert vn.mean.item() == pytest.approx(b.mean().item(), rel=1e-4)
    assert vn.std.item() == pytest.approx(b.std(unbiased=False).item(), rel=1e-3)


def test_value_normalizer_tracks_a_shifting_scale():
    vn = ValueNormalizer(0.9)
    for _ in range(80):
        vn.update(torch.full((50,), 1000.0) + torch.randn(50))
    for _ in range(80):
        vn.update(torch.full((50,), 10.0) + torch.randn(50))
    assert vn.mean.item() < 100


def test_value_normalizer_validation():
    with pytest.raises(ValueError):
        ValueNormalizer(1.0)
    with pytest.raises(FloatingPointError):
        ValueNormalizer().update(torch.tensor([float("nan")]))
    ValueNormalizer().update(torch.zeros(0))


def test_critic_value_denormalises_output():
    c = CentralizedCritic(5, hidden=(8,))
    c.value_norm.update(torch.randn(100) * 20 + 300)
    s = torch.randn(4, 5)
    assert torch.allclose(c.value(s), c(s) * c.value_norm.std + c.value_norm.mean)


def test_value_normalisation_makes_the_critic_fit_large_returns():
    """Without normalisation the critic loss stays huge on O(1e3) targets; with it, it is O(1)."""
    losses = {}
    for flag in (False, True):
        run = make(horizon=32, steps=16, value_norm=flag)
        h = run.train(6)
        losses[flag] = h[-1]["value_loss"]
    assert losses[True] < 20 and losses[False] > 100 * losses[True]


def test_ppo_without_value_norm_still_runs():
    h = make(value_norm=False).train(1)
    assert np.isfinite(h[0]["value_loss"])


# ------------------------------------------------------------------ env hooks / buffer hook
def test_env_observe_requires_reset_and_reflects_queues():
    env = SAGESplitEnv.from_config(cfg_small())
    with pytest.raises(RuntimeError):
        env.observe()
    s0 = env.reset(seed=0)
    env.set_virtual_queues(np.array([6.0, 6.0]), np.array([1.5, 1.5]))
    s1 = env.observe()
    assert not np.allclose(s0["global"], s1["global"]) and np.isin(6.0, s1["global"])
    assert np.array_equal(env.observe()["global"], s1["global"])      # observe is idempotent


def test_update_last_next_glob_validation():
    buf = RolloutBuffer(4, 2, 2, 5, 7)
    with pytest.raises(RuntimeError):
        buf.update_last_next_glob(np.zeros(7))


def test_value_of_slot_stored_in_real_units():
    run = make(); run.start()
    run.critic.value_norm.update(torch.full((10,), 500.0))
    run.step_slot()
    g = torch.as_tensor(run.buffer.glob[0])[None]
    assert run.buffer.value[0] == pytest.approx(run.critic.value(g).item(), rel=1e-4)


def test_gae_bootstraps_from_denormalised_critic_values():
    from algorithms.buffer import compute_gae
    run = make(horizon=8, steps=100); run.start()
    run.critic.value_norm.update(torch.full((10,), 500.0) + torch.arange(10.0))
    while not run.buffer.full:
        run.step_slot()
    run.buffer.finish(run.critic, 0.99, 0.95)
    with torch.no_grad():
        nv = run.critic.value(torch.as_tensor(run.buffer.next_glob)).double().numpy()
    assert np.abs(nv).max() > 100                          # genuinely in real (large) units
    _, adv, ret = compute_gae(run.buffer.reward, run.buffer.value, nv, run.buffer.terminated,
                              run.buffer.episode_end, 0.99, 0.95)
    np.testing.assert_allclose(run.buffer.advantage, adv)
    np.testing.assert_allclose(run.buffer.returns, ret)
