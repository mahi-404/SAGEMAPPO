"""Channel (Eqs. (1), (16), (24)), sensing (Eqs. (3)-(4)) and URLLC threshold tests."""

import numpy as np
import pytest

from environment import channel, constraints, sensing

EPS = 1e-9
N0 = channel.noise_power_density(-174.0, 9.0)


def test_rate_matches_shannon_formula():
    b, p, g = np.array([1e6]), np.array([0.5]), np.array([1e-8])
    rate = channel.achievable_rate(b, p, g, N0, 0.0, EPS)
    expected = b * np.log2(1.0 + p * g / (N0 * b))
    np.testing.assert_allclose(rate, expected, rtol=1e-12)


def test_rate_zero_bandwidth_and_monotone_in_gain():
    assert channel.achievable_rate(np.array([0.0]), np.array([1.0]), np.array([1e-8]), N0, 0.0, EPS)[0] == 0.0
    gains = np.logspace(-12, -6, 20)
    rates = channel.achievable_rate(np.full(20, 1e6), np.full(20, 0.5), gains, N0, 0.0, EPS)
    assert np.all(np.diff(rates) > 0) and np.all(np.isfinite(rates))


def test_rate_zero_power_is_zero_not_nan():
    rate = channel.achievable_rate(np.array([1e6]), np.array([0.0]), np.array([1e-8]), N0, 0.0, EPS)
    assert rate[0] == 0.0


def test_aggregate_gain_uses_only_associated_aps():
    a = np.array([[1.0, 0.0, 1.0]])
    g = np.array([[2.0, 100.0, 3.0]])
    assert channel.aggregate_gain(a, g)[0] == 5.0


def test_fading_is_exponential_with_given_mean():
    rng = np.random.default_rng(0)
    mean = np.full((20000, 1), 3e-9)
    samples = channel.sample_fading_power(rng, mean)
    assert samples.mean() == pytest.approx(3e-9, rel=0.03)
    assert samples.std() == pytest.approx(3e-9, rel=0.05)  # exponential: std == mean


def test_threshold_gain_inverts_rate():
    b, p = np.array([5e6]), np.array([0.4])
    required = np.array([8e7])
    g_th = channel.threshold_gain(required, b, p, N0, 0.0, EPS)
    rate = channel.achievable_rate(b, p, g_th, N0, 0.0, EPS)
    np.testing.assert_allclose(rate, required, rtol=1e-9)


def test_threshold_gain_finite_for_unachievable_rate():
    g = channel.threshold_gain(np.array([1e30]), np.array([1e6]), np.array([0.1]), N0, 0.0, EPS)
    assert np.all(np.isfinite(g))


def test_urllc_equivalence_eq16():
    """P(outage) <= eps  <=>  h_th <= -gamma ln(1-eps)."""
    gamma, eps_u = np.array([2e-9]), 0.01
    h_max = channel.urllc_gain_limit(gamma, eps_u)
    assert channel.outage_probability(h_max, gamma, EPS)[0] == pytest.approx(eps_u, rel=1e-9)
    assert channel.outage_probability(0.9 * h_max, gamma, EPS)[0] < eps_u
    assert channel.outage_probability(1.1 * h_max, gamma, EPS)[0] > eps_u


def test_sensing_variance_eq3_and_guard():
    var = sensing.sensing_variance(np.array([0.1]), np.array([2e6]), 1e3, EPS)
    assert var[0] == pytest.approx(1e3 / (0.1 * 2e6))
    zero = sensing.sensing_variance(np.array([0.0]), np.array([2e6]), 1e3, EPS)
    assert np.isfinite(zero[0]) and zero[0] > var[0]


def test_velocity_estimate_noise_statistics():
    rng = np.random.default_rng(1)
    v = np.full((1, 50000), 1.5)
    est = sensing.sample_velocity_estimate(rng, v, np.array([0.2]))
    assert est.mean() == pytest.approx(1.5, abs=0.01)
    assert est.std() == pytest.approx(0.2, rel=0.03)


def test_urllc_threshold_calculation_offload():
    """h_th must give exactly the rate needed to fit D_tx in the remaining time budget."""
    offload = np.array([True])
    t_other, tau, bits = np.array([0.03]), 0.1, np.array([2e6])
    b, p = np.array([4e6]), np.array([0.3])
    h_th = constraints.urllc_threshold_gain(
        offload=offload, t_other_s=t_other, tx_bits=bits, b_comm=b, p_comm=p, tau_max_s=tau,
        n0=N0, interference_w=0.0, eps=EPS, cap=1.0)
    rate = channel.achievable_rate(b, p, h_th, N0, 0.0, EPS)
    assert bits[0] / rate[0] == pytest.approx(tau - t_other[0], rel=1e-9)


def test_urllc_threshold_edge_cases():
    kw = dict(tx_bits=np.array([1e6]), b_comm=np.array([4e6]), p_comm=np.array([0.3]),
              tau_max_s=0.1, n0=N0, interference_w=0.0, eps=EPS, cap=1.0)
    # no time budget left -> certain outage -> cap
    assert constraints.urllc_threshold_gain(offload=np.array([True]), t_other_s=np.array([0.2]), **kw)[0] == 1.0
    # fully local meeting the deadline -> no channel dependence
    assert constraints.urllc_threshold_gain(offload=np.array([False]), t_other_s=np.array([0.05]), **kw)[0] == 0.0
    # fully local missing the deadline -> cap
    assert constraints.urllc_threshold_gain(offload=np.array([False]), t_other_s=np.array([0.2]), **kw)[0] == 1.0
