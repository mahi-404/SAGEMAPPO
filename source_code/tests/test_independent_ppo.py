"""Phase 8 tests: Independent PPO baseline."""

import copy
import inspect

import numpy as np
import pytest
import torch

import baselines.independent_ppo as ippo_mod
from baselines.independent_ppo import IndependentPPO
from baselines.runner import run_policy
from environment.sage_env import ACTION_KEYS
from models.actor import HybridActor
from models.critic import CentralizedCritic, LocalCritic
from training.train_sage_mappo import SageMAPPO
from utils.checkpoint import load_model_checkpoint
from utils.config import load_config

CFG = "config/config.yaml"


def cfg_small(horizon=16, steps=8, **extra):
    ov = {"system": {"N_AMM": 2, "M_AP": 2},
          "training": {"ROLLOUT_HORIZON": horizon, "STEPS_PER_EPISODE": steps},
          "ppo": {"warmup_steps": 8, "minibatch_steps": 8}}
    ov.update(extra)
    return load_config(CFG, overrides=ov)


def make(seed=0, **kw):
    return IndependentPPO(cfg_small(**kw), seed=seed)


def flat(m):
    return torch.cat([p.detach().flatten().clone() for p in m.parameters()])


# ------------------------------------------------------------------ structure: what it must NOT have
def test_one_actor_and_one_critic_per_amm_with_no_shared_parameters():
    run = make()
    assert len(run.actors) == len(run.critics) == run.n == 2
    ids = [id(p) for m in (*run.actors, *run.critics) for p in m.parameters()]
    assert len(ids) == len(set(ids))                          # nothing shared at all
    assert not torch.equal(flat(run.actors[0]), flat(run.actors[1]))   # independently initialised


def test_critics_see_only_the_local_observation_not_the_global_state():
    run = make()
    assert all(isinstance(c, LocalCritic) for c in run.critics)
    assert all(c.global_dim == run.env.obs_dim for c in run.critics)
    assert run.env.obs_dim != run.env.global_dim
    assert not any(type(c) is CentralizedCritic for c in run.critics)
    with pytest.raises(ValueError):
        run.critics[0](torch.zeros(1, run.env.global_dim))


def test_no_lyapunov_or_primal_dual_machinery():
    src = inspect.getsource(ippo_mod).lower()
    for banned in ("virtualqueues", "dualvariables", "sage_reward", "lyapunov_reward",
                   "set_virtual_queues", "update_energy_queue", "update_aoi_queue"):
        assert banned not in src, banned
    run = make()
    assert not hasattr(run, "duals") and not hasattr(run, "queues")


def test_observation_queue_columns_stay_zero():
    run = make(); run.start()
    M = 2                                                     # local layout: gain_db (M), aoi, Q_energy, Q_aoi, ...
    for _ in range(10):
        run.step_slot()
        assert (run.state["local"][:, M + 1] == 0).all() and (run.state["local"][:, M + 2] == 0).all()


# ------------------------------------------------------------------ rewards
def one_slot_info(run):
    cap = {}
    orig = run.env.step

    def spy(a):
        out = orig(a); cap["info"] = out[4]; return out
    run.env.step = spy
    run.step_slot()
    run.env.step = orig
    return cap["info"]


def test_individual_reward_is_own_utility_minus_energy_cost():
    run = make(); run.start()
    info = one_slot_info(run)
    expect = info["utility"] - run.omega_e * info["energy"]
    for i in range(2):
        assert run.buffers[i].reward[0] == pytest.approx(expect[i])
    assert run.buffers[0].reward[0] != run.buffers[1].reward[0]


def test_team_reward_gives_everyone_the_sum():
    c = cfg_small(); c["independent_ppo"]["reward"] = "team"
    run = IndependentPPO(c, seed=0); run.start()
    info = one_slot_info(run)
    total = float(np.sum(info["utility"] - run.omega_e * info["energy"]))
    assert run.buffers[0].reward[0] == pytest.approx(total) == pytest.approx(run.buffers[1].reward[0])


def test_safety_costs_are_logged_but_never_in_the_reward():
    run = make(); run.start()
    info = one_slot_info(run)
    assert run.buffers[0].costs["url"][0] == pytest.approx(
        float(np.mean(info["violations"]["url_norm"])))
    assert run.buffers[0].reward[0] == pytest.approx((info["utility"] - run.omega_e * info["energy"])[0])


# ------------------------------------------------------------------ independence of learning
def test_buffers_hold_each_agents_own_observation_and_action_slice():
    run = make(); run.start()
    s0 = run.state["local"].copy()
    run.step_slot()
    for i in range(2):
        b = run.buffers[i]
        np.testing.assert_allclose(b.glob[0], s0[i]); np.testing.assert_allclose(b.local[0, 0], s0[i])
        assert b.split.shape == (16, 1) and b.executed["ap"].shape == (16, 1, 2)
    assert not np.allclose(run.buffers[0].next_glob[0], run.buffers[1].next_glob[0])


def test_each_agent_acts_only_on_its_own_observation():
    run = make(); run.start()
    obs = run.state["local"].copy()
    _, raw = run.joint_action(obs, deterministic=True)
    changed = obs.copy(); changed[1] += 50.0                  # perturb AMM 1 only
    _, raw2 = run.joint_action(changed, deterministic=True)
    for k in ACTION_KEYS:
        np.testing.assert_allclose(np.asarray(raw[k])[0], np.asarray(raw2[k])[0], atol=1e-6)
    assert not np.allclose(raw["c"][1], raw2["c"][1])


def test_updating_one_agent_leaves_the_others_untouched_and_data_does_not_leak():
    from algorithms.ppo import ppo_update
    runs = []
    for tamper in (False, True):
        r = make(seed=3); r.start()
        r.buffers[0].clear(); r.buffers[1].clear()
        while not r.buffers[0].full:
            r.step_slot()
        for i in range(2):
            r.buffers[i].finish(r.critics[i], r.ppo_cfg.gamma, r.ppo_cfg.gae_lambda)
        if tamper:                                            # corrupt agent 1's data only
            r.buffers[1].advantage[:] = 1e3 * np.random.default_rng(0).normal(size=16)
        before = [flat(a) for a in r.actors]
        ppo_update(r.actors[0], r.critics[0], r.buffers[0], *r.opts[0], r.ppo_cfg, r.rng)
        assert torch.equal(flat(r.actors[1]), before[1])      # agent 1 untouched by agent 0's update
        assert not torch.equal(flat(r.actors[0]), before[0])
        runs.append(flat(r.actors[0]))
    assert torch.equal(runs[0], runs[1])                      # agent 0 independent of agent 1's data


# ------------------------------------------------------------------ training gate
@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    out = tmp_path_factory.mktemp("ippo")
    run = make(); init = [flat(a) for a in run.actors]
    h = run.train(3, out)
    return run, h, init, out


def test_gate_finite_nonzero_grads_and_all_agents_learn(trained):
    run, h, init, _ = trained
    assert len(h) == 3
    for row in h:
        assert all(np.isfinite(v) for v in row.values())
        assert row["actor_grad_norm"] > 0 and row["critic_grad_norm"] > 0
    for i in range(2):
        assert not torch.equal(flat(run.actors[i]), init[i])
        assert torch.isfinite(flat(run.actors[i])).all() and torch.isfinite(flat(run.critics[i])).all()


def test_checkpoints_per_agent_and_outputs(trained):
    run, _, _, out = trained
    for f in ("train_log.csv", "config.yaml", "checkpoint/meta.json"):
        assert (out / f).exists()
    for i in range(2):
        d = out / "checkpoint" / f"agent_{i}"
        for f in ("actor.pt", "critic.pt", "optimizer_actor.pt", "optimizer_critic.pt", "meta.json"):
            assert (d / f).exists()
        a = HybridActor.from_config(run.cfg, run.env.obs_dim)
        c = LocalCritic.from_config(run.cfg, run.env.obs_dim)
        load_model_checkpoint(d, a, c)
        obs = torch.randn(3, run.env.obs_dim)
        assert torch.equal(a(obs, deterministic=True).z, run.actors[i](obs, deterministic=True).z)


def test_training_reproducible_for_a_seed_and_seed_sensitive():
    h1 = make(seed=5).train(2); h2 = make(seed=5).train(2); h3 = make(seed=6).train(2)
    assert h1 == h2 and h1[0]["reward"] != h3[0]["reward"]


def test_default_training_length_matches_sage_mappo():
    c = cfg_small(16, 8); c["training"]["EPISODES"] = 3
    assert len(IndependentPPO(c, seed=0).train()) == len(SageMAPPO(copy.deepcopy(c), seed=0).train()) == 2


def test_same_ppo_hyperparameters_and_network_sizes_as_sage_mappo():
    c = cfg_small()
    ip, sg = IndependentPPO(c, seed=0), SageMAPPO(copy.deepcopy(c), seed=0)
    assert ip.ppo_cfg == sg.ppo_cfg
    n_actor = lambda m: sum(p.numel() for p in m.parameters())
    assert n_actor(ip.actors[0]) == n_actor(sg.actor)


def test_validation():
    c = cfg_small(); c["independent_ppo"]["reward"] = "bogus"
    with pytest.raises(ValueError):
        IndependentPPO(c)
    with pytest.raises(ValueError):
        make().train(0)


# ------------------------------------------------------------------ evaluation adapter
def test_policy_adapter_runs_in_the_shared_runner(trained):
    run, *_ = trained
    res = run_policy(run.cfg, run.as_policy(), episodes=2, seed=1)
    assert len(res.slots) == 16 and all(np.isfinite(v) for v in res.summary().values())
    assert res.name == "independent_ppo"


def test_policy_actions_are_feasible_and_ignore_queues(trained):
    run, *_ = trained
    pol = run.as_policy(deterministic=True)
    env = run.env
    env.reset(seed=2); pol.reset(env)
    state = env.observe()
    from algorithms.lyapunov import VirtualQueues
    q0, q1 = VirtualQueues.from_env(env), VirtualQueues.from_env(env)
    q1.q_energy[:] = 1e6
    a0, a1 = pol.act(state, env, q0), pol.act(state, env, q1)
    for k in ACTION_KEYS:
        np.testing.assert_array_equal(a0[k], a1[k])
    assert pol.projector.is_feasible(a0, env.gamma_bar)


def test_scales_to_more_agents():
    c = load_config(CFG, overrides={"system": {"N_AMM": 4, "M_AP": 3},
                                    "training": {"ROLLOUT_HORIZON": 8, "STEPS_PER_EPISODE": 8},
                                    "ppo": {"warmup_steps": 8, "minibatch_steps": 4}})
    run = IndependentPPO(c, seed=0)
    assert len(run.train(1)) == 1 and len(run.actors) == 4


def test_stored_next_state_is_the_observation_seen_at_the_next_slot():
    run = make(horizon=16, steps=8); run.start()
    for _ in range(6):                                        # stays inside the first episode
        run.step_slot()
    for i in range(2):
        b = run.buffers[i]
        np.testing.assert_allclose(b.next_glob[:5], b.glob[1:6])


def test_gae_and_bootstrap_use_the_agents_own_critic():
    from algorithms.buffer import compute_gae
    run = make(horizon=8, steps=100); run.start()
    run.critics[1].value_norm.update(torch.full((10,), 50.0))     # make the two critics clearly different
    while not run.buffers[0].full:
        run.step_slot()
    for i in range(2):
        b = run.buffers[i]
        b.finish(run.critics[i], run.ppo_cfg.gamma, run.ppo_cfg.gae_lambda)
        with torch.no_grad():
            nv = run.critics[i].value(torch.as_tensor(b.next_glob)).double().numpy()
        _, adv, _ = compute_gae(b.reward, b.value, nv, b.terminated, b.episode_end,
                                run.ppo_cfg.gamma, run.ppo_cfg.gae_lambda)
        np.testing.assert_allclose(b.advantage, adv)
    other = run.critics[0].value(torch.as_tensor(run.buffers[1].next_glob)).detach().double().numpy()
    own = run.critics[1].value(torch.as_tensor(run.buffers[1].next_glob)).detach().double().numpy()
    assert np.abs(other - own).max() > 1.0                    # the test can tell the critics apart


def test_iteration_pairs_every_buffer_actor_and_critic_of_the_same_agent():
    import algorithms.ppo as ppo_mod
    run = make(horizon=8, steps=100); run.start()
    seen = {"finish": [], "update": []}
    for i, b in enumerate(run.buffers):
        orig = b.finish
        b.finish = (lambda critic, g, l, i=i, orig=orig: (seen["finish"].append((i, critic)), orig(critic, g, l))[1])
    orig_update = ippo_mod.ppo_update
    ippo_mod.ppo_update = lambda actor, critic, buf, oa, oc, cfg, rng: (
        seen["update"].append((actor, critic, buf, oa, oc)), orig_update(actor, critic, buf, oa, oc, cfg, rng))[1]
    try:
        run.iteration(0)
    finally:
        ippo_mod.ppo_update = orig_update
    for i, critic in seen["finish"]:
        assert critic is run.critics[i]
    for i, (actor, critic, buf, oa, oc) in enumerate(seen["update"]):
        assert actor is run.actors[i] and critic is run.critics[i] and buf is run.buffers[i]
        assert oa is run.opts[i][0] and oc is run.opts[i][1]
