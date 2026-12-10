import copy

import numpy as np
import pytest
import torch

from baselines.runner import resource_violated, run_policy
from environment.sage_env import SAGESplitEnv
from evaluation.policies import SageMAPPOPolicy
from experiments.ablation import VARIANTS, ablated_cfg
from models.actor import to_env_action
from training.train_sage_mappo import SageMAPPO
from utils.config import load_config


@pytest.fixture(scope="module")
def cfg():
    return load_config("config/config.yaml", overrides={"training": {"STEPS_PER_EPISODE": 16, "ROLLOUT_HORIZON": 16}})


def _train(cfg, **sw):
    c = ablated_cfg(cfg, sw)
    t = SageMAPPO(c, seed=3); t.start(); t.train(2)
    return t


def test_full_default_updates_queues_and_duals(cfg):
    t = _train(cfg)
    assert t.queues.q_energy.max() > 0 or t.queues.q_aoi.max() > 0
    assert t.use_queues and t.use_duals and t.use_projection


def test_no_queues_keeps_queues_zero_and_obs_zero(cfg):
    t = _train(cfg, lyapunov_queues=False)
    assert np.all(t.queues.q_energy == 0) and np.all(t.queues.q_aoi == 0)
    assert np.all(t.state["local"][:, cfg["system"]["M_AP"] + 1: cfg["system"]["M_AP"] + 3] == 0)


def test_no_duals_keeps_multipliers_zero(cfg):
    c = copy.deepcopy(cfg); c["primal_dual"]["lambda_init"] = {k: 0.7 for k in ("url", "trk", "sem", "risk")}
    t = _train(c, primal_dual=False)
    assert all(v == 0.0 for v in t.duals.values.values())
    assert all(h["lambda_used_url"] == 0.0 and h["lambda_url"] == 0.0 for h in t.history)
    t2 = _train(c)                       # control: with duals the multipliers move away from init
    assert t2.history[0]["lambda_used_url"] == pytest.approx(0.7)


def test_no_projection_executes_raw_action(cfg):
    c = ablated_cfg(cfg, {"projection": False})
    t = SageMAPPO(c, seed=3); t.start()
    calls = []
    t.projector.project = lambda *a, **k: calls.append(1)
    seen = []
    orig = t.env.step
    t.env.step = lambda a: (seen.append(a), orig(a))[1]
    t.step_slot()
    assert calls == [] and len(seen) == 1
    assert seen[0] is not None and np.asarray(seen[0]["b_comm"]).shape == (c["system"]["N_AMM"],)
    # with projection the projector IS called
    t2 = SageMAPPO(cfg, seed=3); t2.start(); n = []
    orig_p = t2.projector.project
    t2.projector.project = lambda *a, **k: (n.append(1), orig_p(*a, **k))[1]
    t2.step_slot()
    assert n == [1]


def test_resource_violation_flag(cfg):
    env = SAGESplitEnv.from_config(cfg); env.reset(seed=1)
    a = env.sample_feasible_action(np.random.default_rng(0))
    assert not resource_violated(env.step(a)[4]["violations"])
    env.reset(seed=1)
    b = dict(a); b["b_comm"] = a["b_comm"] * 3.0
    assert resource_violated(env.step(b)[4]["violations"])


def test_policy_masks_queue_features_and_skips_projection(cfg):
    env = SAGESplitEnv.from_config(cfg); env.reset(seed=1)
    env.set_virtual_queues(np.full(3, 5.0), np.full(3, 7.0))
    s = env.observe()
    M = env.p.n_ap
    assert np.all(s["local"][:, M + 1] == 5.0) and np.all(s["local"][:, M + 2] == 7.0)     # layout assumption
    t = SageMAPPO(ablated_cfg(cfg, {"lyapunov_queues": False, "projection": False}), seed=3)
    pol = SageMAPPOPolicy(t.actor, t.cfg, deterministic=True); pol.reset(env)
    m = pol._mask(s["local"], env)
    assert np.all(m[:, M + 1: M + 3] == 0) and np.array_equal(m[:, :M + 1], s["local"][:, :M + 1])
    assert np.array_equal(m[:, M + 3:], s["local"][:, M + 3:])
    a = pol.act(s, env, None)
    with torch.no_grad():
        raw = to_env_action(env, t.actor(torch.as_tensor(m, dtype=torch.float32), deterministic=True))
    np.testing.assert_allclose(a["b_comm"], raw["b_comm"])          # no repair applied
    full = SageMAPPOPolicy(t.actor, cfg, True); full.reset(env)
    assert not full.mask_queues and full.use_projection


def test_variants_table():
    assert set(VARIANTS) == {"A", "B", "C", "D", "E"}
    assert VARIANTS["B"][2] == {"lyapunov_queues": False} and VARIANTS["D"][2] == {"projection": False}
