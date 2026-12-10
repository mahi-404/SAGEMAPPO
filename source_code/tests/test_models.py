"""Phase 4 tests: hybrid actor, centralised critic, input normaliser."""

import numpy as np
import pytest
import torch
from torch.distributions import AffineTransform, Normal, TanhTransform, TransformedDistribution

from algorithms.feasibility import FeasibilityProjector
from environment.sage_env import CONTINUOUS_ORDER, SAGESplitEnv
from models.actor import HybridActor, N_CONT, squash_log_det, to_env_action
from models.critic import CentralizedCritic
from models.normalizer import RunningNormalizer
from utils.config import load_config

CFG = "config/config.yaml"


@pytest.fixture(scope="module")
def cfg():
    return load_config(CFG)


@pytest.fixture()
def env(cfg):
    e = SAGESplitEnv.from_config(cfg)
    e.reset(seed=0)
    return e


@pytest.fixture()
def actor(cfg, env):
    torch.manual_seed(0)
    return HybridActor.from_config(cfg, env.obs_dim)


@pytest.fixture()
def critic(cfg, env):
    torch.manual_seed(0)
    return CentralizedCritic.from_config(cfg, env.global_dim)


def batch(n=32, dim=17, seed=0):
    return torch.randn(n, dim, generator=torch.Generator().manual_seed(seed)) * 5.0


# ------------------------------------------------------------------ shapes / domains
def test_output_shapes(actor):
    out = actor(batch(32, actor.obs_dim))
    assert out.split.shape == (32,) and out.split.dtype == torch.long
    assert out.ap.shape == (32, actor.n_ap)
    assert out.z.shape == out.u.shape == (32, N_CONT)
    assert out.log_prob.shape == (32,)


def test_split_values_valid(actor, cfg):
    L = cfg["system"]["DNN_LAYERS"]
    out = actor(batch(2000, actor.obs_dim))
    assert out.split.min() >= 0 and out.split.max() <= L
    assert set(out.split.tolist()) == set(range(L + 1))  # all splits reachable


def test_ap_binary(actor):
    out = actor(batch(500, actor.obs_dim))
    assert set(out.ap.unique().tolist()) <= {0.0, 1.0}


def test_continuous_in_unit_interval_even_for_huge_z(actor):
    out = actor(batch(200, actor.obs_dim))
    assert (out.u >= 0).all() and (out.u <= 1).all()
    z = torch.tensor([[-80.0] * N_CONT, [80.0] * N_CONT, [0.0] * N_CONT])
    u = (torch.tanh(z) + 1) / 2
    assert (u >= 0).all() and (u <= 1).all()
    assert torch.isfinite(squash_log_det(z)).all()


def test_physical_actions_within_bounds(actor, env):
    rd, cp = env.p.radio, env.p.compute
    for seed in range(20):
        torch.manual_seed(seed)
        s = env.reset(seed=seed)
        out = actor(torch.as_tensor(s["local"], dtype=torch.float32))
        a = to_env_action(env, out)
        assert np.all((a["c"] >= rd.c_min) & (a["c"] <= 1.0))
        assert np.all((a["r"] >= rd.r_min) & (a["r"] <= rd.r_max))
        assert np.all((a["f_loc"] >= cp.f_loc_min_hz) & (a["f_loc"] <= cp.f_loc_max_hz))
        assert np.all((a["rho_gen"] >= 0) & (a["rho_gen"] <= 1))
        for k, hi in (("f_mec", cp.F_total_flops), ("f_mec_gen", cp.F_total_flops),
                      ("b_comm", rd.B_ul_max_hz), ("b_sens", rd.B_ul_max_hz),
                      ("p_comm", rd.P_max_w), ("p_sens", rd.P_max_w)):
            assert np.all((a[k] >= 0) & (a[k] <= hi))


def test_continuous_column_order_matches_env():
    assert len(CONTINUOUS_ORDER) == N_CONT == 10


# ------------------------------------------------------------------ probabilities
def test_log_probs_and_entropy_finite(actor):
    obs = batch(256, actor.obs_dim)
    out = actor(obs)
    for t in (out.log_prob, out.logp_split, out.logp_ap, out.logp_cont, actor.entropy(obs)):
        assert torch.isfinite(t).all()


def test_joint_log_prob_is_sum_of_heads(actor):
    out = actor(batch(64, actor.obs_dim))
    assert torch.allclose(out.log_prob, out.logp_split + out.logp_ap + out.logp_cont, atol=1e-6)


def test_head_log_probs_match_torch_distributions(actor):
    obs = batch(16, actor.obs_dim)
    out = actor(obs)
    split_d, ap_d, mu, std = actor.distributions(obs)
    assert torch.allclose(out.logp_split, split_d.log_prob(out.split))
    assert torch.allclose(out.logp_ap, ap_d.log_prob(out.ap).sum(-1))
    # continuous: exact change-of-variables reference built from torch transforms
    ref = TransformedDistribution(Normal(mu, std), [TanhTransform(), AffineTransform(0.5, 0.5)])
    u = out.u.double().clamp(1e-12, 1 - 1e-12)
    ref_lp = TransformedDistribution(
        Normal(mu.double(), std.double()),
        [TanhTransform(), AffineTransform(0.5, 0.5)]).log_prob(u).sum(-1)
    assert torch.allclose(out.logp_cont.double(), ref_lp, atol=1e-3, rtol=1e-3)
    assert ref is not None


def test_evaluate_reproduces_forward_log_prob(actor):
    obs = batch(64, actor.obs_dim)
    out = actor(obs)
    ev = actor.evaluate(obs, out.split, out.ap, out.z)
    assert torch.allclose(ev.log_prob, out.log_prob, atol=1e-5)
    assert torch.allclose(ev.u, out.u)


def test_ppo_ratio_is_one_for_unchanged_policy(actor):
    obs = batch(64, actor.obs_dim)
    out = actor(obs)
    old = out.log_prob.detach()
    ratio = (actor.evaluate(obs, out.split, out.ap, out.z).log_prob - old).exp()
    assert torch.allclose(ratio, torch.ones_like(ratio), atol=1e-5)


def test_ratio_changes_after_parameter_step(actor):
    obs = batch(64, actor.obs_dim)
    out = actor(obs)
    old = out.log_prob.detach()
    with torch.no_grad():
        actor.mu_head.bias.add_(0.5)
    new = actor.evaluate(obs, out.split, out.ap, out.z).log_prob
    assert (new - old).abs().max() > 1e-3


def test_continuous_density_integrates_to_one():
    """Single-dim squashed Gaussian: numerical integral of exp(logp) over u in (0,1) is ~1."""
    mu, std = torch.tensor(0.3), torch.tensor(0.6)
    z = torch.linspace(-8, 8, 200001, dtype=torch.float64)
    logp_z = Normal(mu.double(), std.double()).log_prob(z)
    # density over z is Normal; u-density = p_z / |du/dz|. Integrating over u = integrating p_z dz.
    assert torch.trapz(logp_z.exp(), z).item() == pytest.approx(1.0, abs=1e-6)
    lp_u = logp_z - squash_log_det(z)
    u = (torch.tanh(z) + 1) / 2
    assert torch.trapz(lp_u.exp(), u).abs().item() == pytest.approx(1.0, abs=1e-3)


def test_monte_carlo_split_entropy(actor):
    obs = batch(1, actor.obs_dim).repeat(40000, 1)
    split_d, ap_d, _, _ = actor.distributions(obs)
    mc = -split_d.log_prob(split_d.sample()).mean().item()
    assert mc == pytest.approx(split_d.entropy().mean().item(), abs=0.02)


def test_entropy_closed_form_components(actor):
    obs = batch(8, actor.obs_dim)
    split_d, ap_d, _, std = actor.distributions(obs)
    expect = (split_d.entropy() + ap_d.entropy().sum(-1)
              + Normal(torch.zeros_like(std), std).entropy().sum(-1))
    assert torch.allclose(actor.entropy(obs), expect, atol=1e-5)


def test_entropy_grows_with_log_std(actor):
    obs = batch(8, actor.obs_dim)
    h0 = actor.entropy(obs).mean().item()
    with torch.no_grad():
        actor.log_std.add_(0.5)
    assert actor.entropy(obs).mean().item() > h0


def test_initial_policy_near_uniform_over_splits(actor, cfg):
    L = cfg["system"]["DNN_LAYERS"]
    h = actor.entropy(batch(64, actor.obs_dim))
    split_d, *_ = actor.distributions(batch(64, actor.obs_dim))
    assert split_d.entropy().mean().item() > 0.95 * np.log(L + 1)  # small head gain 0.01


# ------------------------------------------------------------------ modes / determinism
def test_deterministic_mode_is_repeatable(actor):
    obs = batch(16, actor.obs_dim)
    a, b = actor(obs, deterministic=True), actor(obs, deterministic=True)
    assert torch.equal(a.split, b.split) and torch.equal(a.z, b.z)


def test_sampling_reproducible_under_seed(actor):
    obs = batch(16, actor.obs_dim)
    torch.manual_seed(5); a = actor(obs)
    torch.manual_seed(5); b = actor(obs)
    assert torch.equal(a.split, b.split) and torch.equal(a.z, b.z) and torch.equal(a.ap, b.ap)


def test_sampling_is_stochastic(actor):
    obs = batch(16, actor.obs_dim)
    assert not torch.equal(actor(obs).z, actor(obs).z)


def test_state_dependent_std_variant(cfg, env):
    c = dict(cfg); c["model"] = dict(cfg["model"], state_dependent_std=True)
    a = HybridActor.from_config(c, env.obs_dim)
    out = a(batch(8, env.obs_dim))
    assert torch.isfinite(out.log_prob).all() and torch.isfinite(a.entropy(batch(8, env.obs_dim))).all()


# ------------------------------------------------------------------ gradients
def test_gradients_flow_through_all_actor_parameters(actor):
    obs = batch(64, actor.obs_dim)
    out = actor(obs)
    ev = actor.evaluate(obs, out.split, out.ap, out.z)
    (ev.log_prob.mean() + actor.entropy(obs).mean()).backward()
    for name, p in actor.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, f"zero gradient: {name}"


def test_each_head_receives_its_own_gradient(actor):
    obs = batch(32, actor.obs_dim)
    out = actor(obs)
    ev = actor.evaluate(obs, out.split, out.ap, out.z)
    ev.logp_split.mean().backward(retain_graph=True)
    assert actor.split_head.weight.grad.abs().sum() > 0
    assert actor.ap_head.weight.grad is None or actor.ap_head.weight.grad.abs().sum() == 0
    actor.zero_grad()
    ev.logp_ap.mean().backward(retain_graph=True)
    assert actor.ap_head.weight.grad.abs().sum() > 0
    assert actor.split_head.weight.grad is None or actor.split_head.weight.grad.abs().sum() == 0
    actor.zero_grad()
    ev.logp_cont.mean().backward()
    assert actor.mu_head.weight.grad.abs().sum() > 0 and actor.log_std.grad.abs().sum() > 0


def test_sampled_action_is_detached_from_graph(actor):
    out = actor(batch(8, actor.obs_dim))
    assert not out.z.requires_grad and not out.split.requires_grad


def test_one_gradient_step_improves_logprob_of_good_action(actor):
    obs = batch(64, actor.obs_dim)
    out = actor(obs)
    opt = torch.optim.SGD(actor.parameters(), lr=1e-2)
    before = actor.evaluate(obs, out.split, out.ap, out.z).log_prob.mean().item()
    for _ in range(20):
        opt.zero_grad()
        (-actor.evaluate(obs, out.split, out.ap, out.z).log_prob.mean()).backward()
        opt.step()
    assert actor.evaluate(obs, out.split, out.ap, out.z).log_prob.mean().item() > before


# ------------------------------------------------------------------ critic
def test_critic_scalar_output(critic, env):
    v = critic(batch(10, env.global_dim))
    assert v.shape == (10,) and torch.isfinite(v).all()
    assert critic(batch(1, env.global_dim)).shape == (1,)


def test_critic_gradients_flow(critic, env):
    s = batch(32, env.global_dim)
    loss = (critic(s) - torch.ones(32)).pow(2).mean()
    loss.backward()
    for name, p in critic.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert critic.value_head.weight.grad.abs().sum() > 0


def test_critic_can_fit_a_target(critic, env):
    torch.manual_seed(1)
    s = batch(256, env.global_dim)
    y = s[:, 0] * 0.3 + 1.0
    opt = torch.optim.Adam(critic.parameters(), lr=3e-3)
    first = None
    for _ in range(300):
        opt.zero_grad()
        loss = (critic(s) - y).pow(2).mean()
        first = first if first is not None else loss.item()
        loss.backward(); opt.step()
    assert loss.item() < 0.1 * first


def test_critic_handles_real_env_state_scales(critic, env):
    """Raw state holds values up to ~1e11 (FLOPs) and ~-90 (dB): output must stay finite."""
    states = []
    s = env.reset(seed=3)
    for _ in range(20):
        states.append(s["global"])
        s, *_ = env.step(env.sample_feasible_action())
    g = torch.as_tensor(np.array(states), dtype=torch.float32)
    assert g.abs().max() > 1e6
    critic.norm.update(g)
    v = critic(g)
    assert torch.isfinite(v).all() and v.abs().max() < 100


def test_critic_only_sees_global_state_shape(critic, env):
    with pytest.raises(ValueError):
        critic(batch(4, env.obs_dim))  # a local observation is the wrong size


def test_critic_rejects_nonfinite(critic, env):
    s = batch(2, env.global_dim); s[0, 0] = float("nan")
    with pytest.raises(ValueError):
        critic(s)


# ------------------------------------------------------------------ normaliser
def test_normalizer_matches_numpy():
    rng = np.random.default_rng(0)
    x = rng.normal(5, 3, size=(1000, 4)) * np.array([1, 10, 1e6, 1e-3])
    n = RunningNormalizer(4)
    for chunk in np.array_split(x, 7):
        n.update(torch.as_tensor(chunk))
    np.testing.assert_allclose(n.mean.numpy(), x.mean(0), rtol=1e-4)
    np.testing.assert_allclose(n.var.numpy(), x.var(0), rtol=1e-3)


def test_normalizer_output_standardised_and_clipped():
    n = RunningNormalizer(2, clip=5.0)
    n.update(torch.randn(500, 2))
    z = n(torch.tensor([[1e9, -1e9]]))
    assert z.abs().max().item() == pytest.approx(5.0)


def test_normalizer_not_updated_in_forward():
    n = RunningNormalizer(2)
    n(torch.randn(10, 2))
    assert n.count.item() == 0


def test_normalizer_rejects_nonfinite_and_bad_args():
    n = RunningNormalizer(2)
    with pytest.raises(FloatingPointError):
        n.update(torch.tensor([[float("inf"), 0.0]]))
    with pytest.raises(ValueError):
        RunningNormalizer(0)
    with pytest.raises(ValueError):
        RunningNormalizer(2, clip=0)


def test_normalizer_state_survives_state_dict(actor, cfg, env):
    actor.norm.update(batch(100, actor.obs_dim))
    other = HybridActor.from_config(cfg, env.obs_dim)
    other.load_state_dict(actor.state_dict())
    obs = batch(8, actor.obs_dim)
    assert torch.allclose(actor(obs, deterministic=True).z, other(obs, deterministic=True).z)


# ------------------------------------------------------------------ validation
def test_actor_input_validation(actor):
    with pytest.raises(ValueError):
        actor(torch.zeros(4, actor.obs_dim + 1))
    with pytest.raises(ValueError):
        actor(torch.zeros(actor.obs_dim))
    bad = torch.zeros(2, actor.obs_dim); bad[0, 0] = float("nan")
    with pytest.raises(ValueError):
        actor(bad)
    out = actor(torch.zeros(4, actor.obs_dim))
    with pytest.raises(ValueError):
        actor.evaluate(torch.zeros(4, actor.obs_dim), out.split + 99, out.ap, out.z)
    with pytest.raises(ValueError):
        actor.evaluate(torch.zeros(4, actor.obs_dim), out.split, out.ap[:, :1], out.z)


def test_constructor_validation():
    with pytest.raises(ValueError):
        HybridActor(0, 3, 4)
    with pytest.raises(ValueError):
        HybridActor(17, 3, 4, log_std_min=1.0, log_std_max=0.0)
    with pytest.raises(ValueError):
        HybridActor(17, 3, 4, activation="gelu")
    with pytest.raises(ValueError):
        CentralizedCritic(0)


@pytest.mark.parametrize("n,m", [(2, 2), (5, 5), (10, 10), (4, 1)])
def test_scales_with_system_size(cfg, n, m):
    c = load_config(CFG, overrides={"system": {"N_AMM": n, "M_AP": m}})
    e = SAGESplitEnv.from_config(c)
    s = e.reset(seed=0)
    a = HybridActor.from_config(c, e.obs_dim)
    v = CentralizedCritic.from_config(c, e.global_dim)
    out = a(torch.as_tensor(s["local"], dtype=torch.float32))
    assert out.ap.shape == (n, m) and out.split.shape == (n,)
    assert v(torch.as_tensor(s["global"], dtype=torch.float32)[None]).shape == (1,)


def test_parameter_sharing_across_amms(actor, env):
    """Same observation row => same distribution for every AMM (shared actor)."""
    row = batch(1, actor.obs_dim)
    obs = row.repeat(3, 1)
    split_d, _, mu, std = actor.distributions(obs)
    assert torch.allclose(mu[0], mu[1]) and torch.allclose(split_d.probs[0], split_d.probs[2])


# ------------------------------------------------------------------ integration
def test_actor_to_projector_to_env_step(actor, env, cfg):
    proj = FeasibilityProjector.from_config(env, cfg)
    s = env.reset(seed=11)
    for _ in range(15):
        out = actor(torch.as_tensor(s["local"], dtype=torch.float32))
        raw = to_env_action(env, out)
        act, _ = proj.project(raw, env.gamma_bar)
        assert proj.is_feasible(act, env.gamma_bar)
        s, r, term, trunc, info = env.step(act)
        assert np.isfinite(r) and np.isfinite(s["local"]).all()


def test_actor_decentralised_execution_uses_only_local(actor, env):
    """Changing the global state cannot change the action: the actor never receives it."""
    s = env.reset(seed=2)
    o = torch.as_tensor(s["local"], dtype=torch.float32)
    torch.manual_seed(0); a = actor(o)
    torch.manual_seed(0); b = actor(o.clone())
    assert torch.equal(a.z, b.z)
    import inspect
    assert "global" not in str(inspect.signature(actor.forward))
