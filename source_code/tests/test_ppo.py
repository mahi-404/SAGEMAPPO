"""Phase 5 tests: GAE, rollout buffer, PPO objective/update, MAPPO structure, training gate."""

import numpy as np
import pytest
import torch

from algorithms.buffer import RolloutBuffer, compute_gae
from algorithms.ppo import PPOConfig, clipped_surrogate, expand_advantage, make_optimizers, ppo_update
from algorithms.primal_dual import CONSTRAINT_KEYS
from environment.sage_env import ACTION_KEYS, SAGESplitEnv
from models.actor import HybridActor
from models.critic import CentralizedCritic
from training.train_ppo import train
from utils.checkpoint import load_model_checkpoint, save_model_checkpoint
from utils.config import load_config

CFG = "config/config.yaml"


def small_cfg(**train_over):
    t = {"ROLLOUT_HORIZON": 32, "STEPS_PER_EPISODE": 16}
    t.update(train_over)
    return load_config(CFG, overrides={"system": {"N_AMM": 2, "M_AP": 2}, "training": t,
                                       "ppo": {"warmup_steps": 16, "minibatch_steps": 8}})


# ------------------------------------------------------------------ GAE / TD
def test_td_residual_and_gae_hand_computed():
    r = np.array([1.0, 2.0, 3.0]); v = np.array([0.5, 1.0, 1.5]); nv = np.array([1.0, 1.5, 2.0])
    term = np.zeros(3, bool); end = np.array([False, False, True])
    g, lam = 0.9, 0.8
    d, a, ret = compute_gae(r, v, nv, term, end, g, lam)
    d_ref = [1 + 0.9 * 1.0 - 0.5, 2 + 0.9 * 1.5 - 1.0, 3 + 0.9 * 2.0 - 1.5]
    np.testing.assert_allclose(d, d_ref)
    a2 = d_ref[2]
    a1 = d_ref[1] + g * lam * a2
    a0 = d_ref[0] + g * lam * a1
    np.testing.assert_allclose(a, [a0, a1, a2])
    np.testing.assert_allclose(ret, a + v)


def test_gae_matches_explicit_sum_definition():
    rng = np.random.default_rng(0)
    T = 40
    r, v, nv = rng.normal(size=T), rng.normal(size=T), rng.normal(size=T)
    end = np.zeros(T, bool); end[[9, 24, T - 1]] = True
    g, lam = 0.97, 0.9
    d, a, _ = compute_gae(r, v, nv, np.zeros(T, bool), end, g, lam)
    for t in range(T):
        tot, l = 0.0, 0
        while t + l < T:
            tot += (g * lam) ** l * d[t + l]
            if end[t + l]:
                break
            l += 1
        assert a[t] == pytest.approx(tot)


def test_lambda_zero_gives_td_residual():
    rng = np.random.default_rng(1)
    r, v, nv = rng.normal(size=10), rng.normal(size=10), rng.normal(size=10)
    d, a, _ = compute_gae(r, v, nv, np.zeros(10, bool), np.zeros(10, bool), 0.9, 0.0)
    np.testing.assert_allclose(a, d)


def test_lambda_one_gamma_one_is_monte_carlo():
    r = np.array([1.0, 2.0, 3.0, 4.0]); v = np.array([0.3, -0.2, 0.9, 0.1])
    nv = np.append(v[1:], 5.0)               # bootstrap value 5 at the end
    end = np.array([False, False, False, True])
    _, _, ret = compute_gae(r, v, nv, np.zeros(4, bool), end, 1.0, 1.0)
    np.testing.assert_allclose(ret, [1 + 2 + 3 + 4 + 5, 2 + 3 + 4 + 5, 3 + 4 + 5, 4 + 5])


def test_termination_zeroes_bootstrap_truncation_keeps_it():
    r, v, nv = np.array([1.0]), np.array([0.0]), np.array([10.0])
    _, a_trunc, _ = compute_gae(r, v, nv, np.array([False]), np.array([True]), 0.9, 0.95)
    _, a_term, _ = compute_gae(r, v, nv, np.array([True]), np.array([True]), 0.9, 0.95)
    assert a_trunc[0] == pytest.approx(1 + 9.0) and a_term[0] == pytest.approx(1.0)


def test_advantage_does_not_leak_across_episode_boundary():
    r = np.array([0.0, 0.0, 100.0, 0.0]); z = np.zeros(4)
    end = np.array([False, True, False, True])
    _, a, _ = compute_gae(r, z, z, np.zeros(4, bool), end, 0.99, 0.95)
    assert a[0] == 0.0 and a[1] == 0.0 and a[2] == 100.0


def test_gae_validation():
    ok = np.zeros(3)
    b = np.zeros(3, bool)
    with pytest.raises(ValueError):
        compute_gae(ok, ok, np.zeros(2), b, b, 0.9, 0.9)
    with pytest.raises(ValueError):
        compute_gae(ok, ok, ok, b, b, 1.5, 0.9)
    with pytest.raises(ValueError):
        compute_gae(ok, ok, ok, np.array([True, False, False]), b, 0.9, 0.9)
    with pytest.raises(FloatingPointError):
        compute_gae(np.array([np.nan, 0, 0]), ok, ok, b, b, 0.9, 0.9)


# ------------------------------------------------------------------ buffer
def filled_buffer(cap=16, n=2, m=2, obs=5, glob=7, seed=0, critic=None):
    rng = np.random.default_rng(seed)
    buf = RolloutBuffer(cap, n, m, obs, glob)
    for i in range(cap):
        executed = {k: (np.ones((n, m)) if k == "ap" else np.ones(n, np.int64) if k == "split"
                        else np.full(n, 0.5)) for k in ACTION_KEYS}
        buf.add(glob=rng.normal(size=glob), local=rng.normal(size=(n, obs)),
                split=rng.integers(0, 5, n), ap=rng.integers(0, 2, (n, m)),
                z=rng.normal(size=(n, 10)), logp=rng.normal(size=n), executed=executed,
                reward=float(rng.normal()), costs={k: float(i) for k in CONSTRAINT_KEYS},
                value=float(rng.normal()), next_glob=rng.normal(size=glob),
                terminated=False, truncated=(i % 8 == 7))
    if critic is not None:
        buf.finish(critic, 0.99, 0.95)
    return buf


def test_buffer_fill_full_and_overflow():
    buf = filled_buffer()
    assert buf.full and buf.size == 16
    with pytest.raises(RuntimeError):
        buf.add(glob=np.zeros(7), local=np.zeros((2, 5)), split=np.zeros(2), ap=np.zeros((2, 2)),
                z=np.zeros((2, 10)), logp=np.zeros(2), executed={}, reward=0.0, costs={},
                value=0.0, next_glob=np.zeros(7), terminated=False, truncated=False)


def test_buffer_stores_required_fields_including_raw_and_executed():
    buf = filled_buffer()
    for name in ("glob", "next_glob", "local", "split", "ap", "z", "logp", "reward", "value",
                 "terminated", "episode_end"):
        assert getattr(buf, name).shape[0] == 16
    assert set(buf.executed) == set(ACTION_KEYS) and set(buf.costs) == set(CONSTRAINT_KEYS)
    assert buf.episode_end.sum() == 2 and not buf.terminated.any()


def test_buffer_mean_costs():
    buf = filled_buffer()
    assert buf.mean_costs()["url"] == pytest.approx(np.mean(np.arange(16)))
    with pytest.raises(ValueError):
        RolloutBuffer(4, 2, 2, 5, 7).mean_costs()


def test_buffer_input_validation():
    buf = RolloutBuffer(4, 2, 2, 5, 7)
    base = dict(glob=np.zeros(7), local=np.zeros((2, 5)), split=np.zeros(2, int), ap=np.zeros((2, 2)),
                z=np.zeros((2, 10)), logp=np.zeros(2),
                executed={k: np.zeros(2) for k in ACTION_KEYS},
                reward=0.0, costs={k: 0.0 for k in CONSTRAINT_KEYS}, value=0.0,
                next_glob=np.zeros(7), terminated=False, truncated=False)
    for bad in (dict(local=np.zeros((3, 5))), dict(reward=float("nan")),
                dict(logp=np.array([np.nan, 0.0])), dict(costs={"url": 0.0}),
                dict(executed={"split": np.zeros(2)})):
        with pytest.raises((ValueError, FloatingPointError, KeyError)):
            buf.add(**{**base, **bad})
    with pytest.raises(RuntimeError):
        buf.finish(None, 0.9, 0.9)
    with pytest.raises(ValueError):
        RolloutBuffer(0, 2, 2, 5, 7)


def test_finish_uses_critic_values_of_next_state():
    critic = CentralizedCritic(7, hidden=(8,))
    buf = filled_buffer(critic=critic)
    with torch.no_grad():
        nv = critic(torch.as_tensor(buf.next_glob)).double().numpy()
    d, a, ret = compute_gae(buf.reward, buf.value, nv, buf.terminated, buf.episode_end, 0.99, 0.95)
    np.testing.assert_allclose(buf.advantage, a); np.testing.assert_allclose(buf.returns, ret)


def test_minibatches_cover_every_slot_once_and_normalize_advantage():
    buf = filled_buffer(critic=CentralizedCritic(7, hidden=(8,)))
    seen, advs = [], []
    for mb in buf.iter_minibatches(5, np.random.default_rng(0)):
        seen += mb["idx"].tolist(); advs.append(mb["adv"])
        assert mb["local"].shape[1:] == (2, 5) and mb["old_logp"].shape[1] == 2
    assert sorted(seen) == list(range(16))
    adv = torch.cat(advs)
    assert adv.mean().abs() < 1e-5 and adv.std(unbiased=False) == pytest.approx(1.0, abs=1e-3)
    with pytest.raises(RuntimeError):
        next(filled_buffer().iter_minibatches(4, np.random.default_rng(0)))


def test_clear_resets():
    buf = filled_buffer(); buf.clear()
    assert buf.size == 0 and not buf.full and buf.advantage is None


# ------------------------------------------------------------------ clipped objective
def test_clipped_surrogate_branches():
    eps = 0.2
    f = lambda r, a: clipped_surrogate(torch.tensor([r]), torch.tensor([a]), eps).item()
    assert f(1.0, 2.0) == pytest.approx(2.0)
    assert f(1.5, 2.0) == pytest.approx(1.2 * 2.0)       # A>0, ratio above 1+eps: clipped
    assert f(0.5, 2.0) == pytest.approx(0.5 * 2.0)       # A>0, ratio below: unclipped (min)
    assert f(0.5, -2.0) == pytest.approx(0.8 * -2.0)     # A<0, ratio below 1-eps: clipped
    assert f(1.5, -2.0) == pytest.approx(1.5 * -2.0)     # A<0, ratio above: unclipped (min)
    assert f(1.1, -1.0) == pytest.approx(-1.1)


def test_clipped_region_has_zero_gradient():
    r = torch.tensor([1.5], requires_grad=True)
    clipped_surrogate(r, torch.tensor([1.0]), 0.2).backward()
    assert r.grad.item() == 0.0
    r2 = torch.tensor([1.1], requires_grad=True)
    clipped_surrogate(r2, torch.tensor([1.0]), 0.2).backward()
    assert r2.grad.item() == pytest.approx(1.0)


def test_config_validation():
    PPOConfig().validate()
    for bad in (dict(clip_eps=0.0), dict(gamma=1.5), dict(epochs=0), dict(lr_actor=0.0),
                dict(entropy_coef=-1.0), dict(target_kl=0.0)):
        with pytest.raises(ValueError):
            PPOConfig(**bad).validate()
    assert PPOConfig.from_config(load_config(CFG)).clip_eps == 0.2


# ------------------------------------------------------------------ update mechanics
def make_setup(lr=3e-4, **kw):
    torch.manual_seed(0)
    actor = HybridActor(5, 2, 4, hidden=(16,))
    critic = CentralizedCritic(7, hidden=(16,))
    cfg = PPOConfig(lr_actor=lr, lr_critic=lr, minibatch_steps=8, **kw)
    buf = filled_buffer(critic=critic)
    # make the stored log-probs the CURRENT policy's, so ratio == 1 at the start
    with torch.no_grad():
        ev = actor.evaluate(torch.as_tensor(buf.local.reshape(-1, 5)),
                            torch.as_tensor(buf.split.reshape(-1)),
                            torch.as_tensor(buf.ap.reshape(-1, 2)), torch.as_tensor(buf.z.reshape(-1, 10)))
    buf.logp[:] = ev.log_prob.reshape(16, 2).numpy()
    return actor, critic, buf, cfg, *make_optimizers(actor, critic, cfg)


def params(m):
    return torch.cat([p.detach().flatten().clone() for p in m.parameters()])


def test_ratio_one_and_no_clipping_when_lr_zeroish():
    actor, critic, buf, cfg, oa, oc = make_setup(lr=1e-12)
    st = ppo_update(actor, critic, buf, oa, oc, cfg, np.random.default_rng(0))
    assert st["ratio_mean"] == pytest.approx(1.0, abs=1e-4)
    assert st["approx_kl"] == pytest.approx(0.0, abs=1e-6) and st["clip_frac"] == 0.0


def test_update_changes_parameters_with_finite_stats_and_nonzero_grads():
    actor, critic, buf, cfg, oa, oc = make_setup()
    pa, pc = params(actor), params(critic)
    st = ppo_update(actor, critic, buf, oa, oc, cfg, np.random.default_rng(0))
    assert all(np.isfinite(v) for v in st.values())
    assert st["actor_grad_norm"] > 0 and st["critic_grad_norm"] > 0
    assert (params(actor) - pa).abs().max() > 0 and (params(critic) - pc).abs().max() > 0
    assert torch.isfinite(params(actor)).all() and torch.isfinite(params(critic)).all()


def test_critic_loss_decreases_on_fixed_buffer():
    actor, critic, buf, cfg, oa, oc = make_setup(lr=3e-3, epochs=1)
    first = ppo_update(actor, critic, buf, oa, oc, cfg, np.random.default_rng(0))["value_loss"]
    for _ in range(40):
        last = ppo_update(actor, critic, buf, oa, oc, cfg, np.random.default_rng(1))["value_loss"]
    assert last < first


def test_positive_advantage_raises_probability_of_taken_action():
    """Hand-made bandit: slots whose AMM-0 split was 2 get +A, others -A; P(split=2) must rise."""
    torch.manual_seed(0)
    actor = HybridActor(5, 2, 4, hidden=(16,))
    critic = CentralizedCritic(7, hidden=(8,))
    cfg = PPOConfig(lr_actor=1e-2, lr_critic=1e-3, minibatch_steps=16, epochs=10, entropy_coef=0.0)
    buf = filled_buffer(cap=64, critic=critic)
    buf.split[:] = np.random.default_rng(0).integers(0, 5, buf.split.shape)
    obs = torch.as_tensor(buf.local.reshape(-1, 5))
    with torch.no_grad():
        ev = actor.evaluate(obs, torch.as_tensor(buf.split.reshape(-1)),
                            torch.as_tensor(buf.ap.reshape(-1, 2)), torch.as_tensor(buf.z.reshape(-1, 10)))
    buf.logp[:] = ev.log_prob.reshape(64, 2).numpy()
    good = (buf.split == 2).any(axis=1)
    buf.advantage = np.where(good, 1.0, -1.0); buf.returns = buf.value + buf.advantage
    p_before = actor.distributions(obs)[0].probs[:, 2].mean().item()
    oa, oc = make_optimizers(actor, critic, cfg)
    ppo_update(actor, critic, buf, oa, oc, cfg, np.random.default_rng(0))
    assert actor.distributions(obs)[0].probs[:, 2].mean().item() > p_before


def test_clipping_limits_policy_movement():
    """With a huge lr the clipped objective stops pushing once ratios leave [1-eps,1+eps]."""
    actor, critic, buf, cfg, oa, oc = make_setup(lr=0.05, epochs=8)
    st = ppo_update(actor, critic, buf, oa, oc, cfg, np.random.default_rng(0))
    assert st["clip_frac"] > 0


def test_target_kl_stops_epochs_early():
    actor, critic, buf, cfg, oa, oc = make_setup(lr=0.05, epochs=20, target_kl=1e-6)
    st = ppo_update(actor, critic, buf, oa, oc, cfg, np.random.default_rng(0))
    assert st["epochs_run"] < 20


def test_ppo_update_requires_finished_buffer():
    actor, critic, _, cfg, oa, oc = make_setup()
    with pytest.raises(RuntimeError):
        ppo_update(actor, critic, RolloutBuffer(4, 2, 2, 5, 7), oa, oc, cfg, np.random.default_rng(0))


def test_nonfinite_loss_is_detected():
    actor, critic, buf, cfg, oa, oc = make_setup()
    buf.returns[:] = np.nan
    with pytest.raises(FloatingPointError):
        ppo_update(actor, critic, buf, oa, oc, cfg, np.random.default_rng(0))


# ------------------------------------------------------------------ MAPPO structure
def test_actor_parameters_shared_independent_of_n_amm():
    counts = []
    for n in (2, 5):
        c = load_config(CFG, overrides={"system": {"N_AMM": n, "M_AP": 3}})
        env = SAGESplitEnv.from_config(c)
        counts.append(sum(p.numel() for p in HybridActor.from_config(c, env.obs_dim).parameters()))
    assert counts[0] == counts[1]


def test_decentralised_execution_each_amm_uses_only_its_own_observation():
    torch.manual_seed(0)
    actor = HybridActor(5, 2, 4, hidden=(16,))
    obs = torch.randn(4, 5)
    full = actor(obs, deterministic=True)
    for i in range(4):
        solo = actor(obs[i:i + 1], deterministic=True)
        assert torch.allclose(solo.z, full.z[i:i + 1], atol=1e-6) and torch.equal(solo.split, full.split[i:i + 1])
    changed = obs.clone(); changed[1:] += 5.0
    assert torch.allclose(actor(changed, deterministic=True).z[0], full.z[0], atol=1e-6)


def test_actor_loss_independent_of_global_state_and_critic():
    actor, critic, buf, cfg, oa, oc = make_setup()
    mb = next(buf.iter_minibatches(8, np.random.default_rng(0)))
    def actor_loss():
        B, N, D = mb["local"].shape
        ev = actor.evaluate(mb["local"].reshape(B * N, D), mb["split"].reshape(-1),
                            mb["ap"].reshape(B * N, -1), mb["z"].reshape(B * N, -1))
        return -clipped_surrogate((ev.log_prob - mb["old_logp"].reshape(-1)).exp(),
                                  mb["adv"].repeat_interleave(N), 0.2).item()
    a = actor_loss()
    with torch.no_grad():
        for p in critic.parameters():
            p.add_(1.0)
    assert actor_loss() == a


def test_team_advantage_is_shared_across_amms():
    buf = filled_buffer(critic=CentralizedCritic(7, hidden=(8,)))
    mb = next(buf.iter_minibatches(8, np.random.default_rng(0)))
    assert mb["adv"].shape == (8,) and mb["old_logp"].shape == (8, 2)   # one A_t per slot, N log-probs


# ------------------------------------------------------------------ checkpoint
def test_checkpoint_round_trip(tmp_path):
    actor, critic, buf, cfg, oa, oc = make_setup()
    ppo_update(actor, critic, buf, oa, oc, cfg, np.random.default_rng(0))
    save_model_checkpoint(tmp_path / "ck", actor, critic, oa, oc, {"it": 3})
    for f in ("actor.pt", "critic.pt", "optimizer_actor.pt", "optimizer_critic.pt", "meta.json"):
        assert (tmp_path / "ck" / f).exists()
    a2, c2 = HybridActor(5, 2, 4, hidden=(16,)), CentralizedCritic(7, hidden=(16,))
    o2a, o2c = make_optimizers(a2, c2, cfg)
    meta = load_model_checkpoint(tmp_path / "ck", a2, c2, o2a, o2c)
    assert meta == {"it": 3}
    obs = torch.randn(6, 5)
    assert torch.equal(actor(obs, deterministic=True).z, a2(obs, deterministic=True).z)
    assert torch.equal(critic(torch.randn(3, 7).fill_(0.3)), c2(torch.randn(3, 7).fill_(0.3)))
    assert len(o2a.state_dict()["state"]) == len(oa.state_dict()["state"]) > 0


# ------------------------------------------------------------------ phase gate (end-to-end)
@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    out = tmp_path_factory.mktemp("gate")
    return train(small_cfg(), 3, out_dir=out), out


def test_gate_losses_rewards_finite(trained):
    res, _ = trained
    assert len(res["history"]) == 3
    for row in res["history"]:
        assert all(np.isfinite(v) for k, v in row.items() if k != "mean_episode_return")
        assert row["actor_grad_norm"] > 0 and row["critic_grad_norm"] > 0


def test_gate_parameters_change_and_no_nans(trained):
    res, _ = trained
    sd0 = res["initial_actor"]
    changed = [k for k, p in res["actor"].named_parameters() if (p - sd0[k]).abs().max() > 0]
    assert changed, "no actor parameter changed"
    for m in (res["actor"], res["critic"]):
        assert all(torch.isfinite(p).all() for p in m.parameters())
        assert all(torch.isfinite(b).all() for b in m.buffers())


def test_gate_checkpoint_saved_and_loads(trained):
    res, out = trained
    env = res["env"]
    cfg = small_cfg()
    a = HybridActor.from_config(cfg, env.obs_dim); c = CentralizedCritic.from_config(cfg, env.global_dim)
    meta = load_model_checkpoint(out / "checkpoint", a, c)
    assert meta["iterations"] == 3
    obs = torch.randn(2, env.obs_dim)
    assert torch.equal(a(obs, deterministic=True).z, res["actor"](obs, deterministic=True).z)
    assert (out / "train_log.csv").exists()


def test_training_is_reproducible_for_a_seed():
    h1 = train(small_cfg(), 2, seed=7)["history"]
    h2 = train(small_cfg(), 2, seed=7)["history"]
    for a, b in zip(h1, h2):
        for k in a:
            assert a[k] == b[k] or (np.isnan(a[k]) and np.isnan(b[k])), k
    h3 = train(small_cfg(), 2, seed=8)["history"]
    assert h3[0]["mean_reward"] != h1[0]["mean_reward"]


def test_rollout_crosses_episode_boundaries_and_stores_executed_actions():
    from training.train_ppo import collect_rollout
    from algorithms.feasibility import FeasibilityProjector
    cfg = small_cfg()
    env = SAGESplitEnv.from_config(cfg)
    actor = HybridActor.from_config(cfg, env.obs_dim); critic = CentralizedCritic.from_config(cfg, env.global_dim)
    proj = FeasibilityProjector.from_config(env, cfg)
    buf = RolloutBuffer(40, 2, 2, env.obs_dim, env.global_dim)   # 40 slots, episodes of 16
    env._ep_return_acc = 0.0
    state, rets = collect_rollout(env, actor, critic, proj, buf, env.reset(seed=0), "normalized")
    assert buf.full and buf.episode_end.sum() == 2 and len(rets) == 2
    assert set(buf.executed) == set(ACTION_KEYS)
    assert np.isfinite(buf.reward).all() and np.isfinite(state["local"]).all()
    # the stored executed split equals the projected one (may differ from the raw sample)
    assert buf.executed["split"].shape == (40, 2)


def test_custom_reward_fn_is_used():
    h = train(small_cfg(), 1, reward_fn=lambda r, info: 1.0, seed=0)["history"]
    assert h[0]["mean_reward"] == 1.0


def test_advantage_expansion_aligns_with_flattened_observations():
    adv = torch.tensor([10.0, 20.0, 30.0])
    flat = expand_advantage(adv, 2)
    assert flat.tolist() == [10.0, 10.0, 20.0, 20.0, 30.0, 30.0]
    local = torch.arange(3 * 2).reshape(3, 2, 1).float()          # slot b, AMM i -> value 2b+i
    rows = local.reshape(6, 1)[:, 0]
    for b in range(3):
        for i in range(2):
            assert flat[b * 2 + i] == adv[b] and rows[b * 2 + i] == 2 * b + i


def test_entropy_bonus_raises_policy_entropy():
    """With zero advantage the only actor signal is the entropy bonus."""
    results = {}
    for coef in (0.0, 5.0):
        torch.manual_seed(0)
        actor = HybridActor(5, 2, 4, hidden=(16,))
        critic = CentralizedCritic(7, hidden=(8,))
        cfg = PPOConfig(lr_actor=1e-2, entropy_coef=coef, minibatch_steps=8, epochs=5,
                        normalize_advantage=False)
        buf = filled_buffer(critic=critic)
        buf.advantage[:] = 0.0
        obs = torch.as_tensor(buf.local.reshape(-1, 5))
        with torch.no_grad():
            buf.logp[:] = actor.evaluate(obs, torch.as_tensor(buf.split.reshape(-1)),
                                         torch.as_tensor(buf.ap.reshape(-1, 2)),
                                         torch.as_tensor(buf.z.reshape(-1, 10))).log_prob.reshape(16, 2).numpy()
        oa, oc = make_optimizers(actor, critic, cfg)
        ppo_update(actor, critic, buf, oa, oc, cfg, np.random.default_rng(0))
        results[coef] = actor.entropy(obs).mean().item()
    assert results[5.0] > results[0.0] + 1e-3
