"""Split convention, workload, queueing and latency tests (Eqs. (5)-(8))."""

import numpy as np
import pytest

from environment import latency
from environment.latency import DNNProfile

W = np.array([2e8, 3e8, 3e8, 2e8])
D = np.array([6e6, 2e6, 1e6, 5e5, 1e4])
PROFILE = DNNProfile(W, D)
L = PROFILE.L
EPS = 1e-9


def test_split_convention_endpoints():
    """s=0 raw offload (no local work); s=L fully local (no remote work)."""
    assert PROFILE.local_workload(np.array([0]))[0] == 0.0
    assert PROFILE.remote_workload(np.array([0]))[0] == W.sum()
    assert PROFILE.local_workload(np.array([L]))[0] == W.sum()
    assert PROFILE.remote_workload(np.array([L]))[0] == 0.0


def test_split_convention_intermediate():
    s = np.array([1, 2, 3])
    np.testing.assert_allclose(PROFILE.local_workload(s), [2e8, 5e8, 8e8])
    np.testing.assert_allclose(PROFILE.remote_workload(s), [8e8, 5e8, 2e8])


def test_local_plus_remote_is_total():
    s = np.arange(L + 1)
    np.testing.assert_allclose(PROFILE.local_workload(s) + PROFILE.remote_workload(s), W.sum())


def test_tx_bits_eq6():
    c = np.full(L + 1, 0.5)
    tx = PROFILE.tx_bits(np.arange(L + 1), c)
    np.testing.assert_allclose(tx, [6e6 * 0.5, 2e6 * 0.5, 1e6 * 0.5, 5e5 * 0.5, 0.0])


def test_invalid_split_rejected():
    with pytest.raises(ValueError):
        PROFILE.check_split(np.array([L + 1]))
    with pytest.raises(ValueError):
        PROFILE.check_split(np.array([-1]))
    with pytest.raises(ValueError):
        PROFILE.check_split(np.array([1.5]))


def test_profile_validation():
    with pytest.raises(ValueError):
        DNNProfile(W, D[:-1])
    with pytest.raises(ValueError):
        DNNProfile(np.array([1.0, -1.0]), np.array([1.0, 1.0, 1.0]))


def test_md1_queue_matches_formula():
    r, c_rem, f = np.array([10.0]), np.array([1e9]), np.array([4e10])
    off = np.array([True])
    rho = latency.mec_utilization(r, c_rem, f, off, EPS)
    assert rho[0] == pytest.approx(10.0 * 1e9 / 4e10)
    q = latency.mec_queue_delay(rho, c_rem, f, off, 10.0, EPS)
    mu = f[0] / c_rem[0]
    assert q[0] == pytest.approx(rho[0] / (2.0 * mu * (1.0 - rho[0])))


def test_queue_zero_when_local_and_capped_when_unstable():
    r, c_rem, f = np.array([10.0, 10.0]), np.array([1e9, 1e9]), np.array([5e9, 5e9])
    off = np.array([False, True])
    rho = latency.mec_utilization(r, c_rem, f, off, EPS)
    assert rho[0] == 0.0 and rho[1] == pytest.approx(2.0)
    q = latency.mec_queue_delay(rho, c_rem, f, off, 10.0, EPS)
    assert q[0] == 0.0 and q[1] == 10.0


def _latency(s, rate_ul=5e7, rate_dl=5e7, f_mec=5e10):
    s = np.asarray(s)
    n = len(s)
    off = s < L
    c_rem = PROFILE.remote_workload(s)
    rho = latency.mec_utilization(np.full(n, 10.0), c_rem, np.full(n, f_mec), off, EPS)
    q = latency.mec_queue_delay(rho, c_rem, np.full(n, f_mec), off, 10.0, EPS)
    return latency.compute_latency(
        local_flops=PROFILE.local_workload(s), remote_flops=c_rem,
        tx_bits=PROFILE.tx_bits(s, np.full(n, 0.5)), offload=off,
        f_loc=np.full(n, 1e9), f_mec=np.full(n, f_mec), f_mec_gen=np.full(n, 1e10),
        rho_gen=np.full(n, 0.5), rate_ul=np.full(n, rate_ul), rate_dl=np.full(n, rate_dl),
        queue_delay=q, eta_loc=8.0, c_gen_flops=2e8, s_meta_bits=8e3, cap_s=10.0, eps=EPS)


def test_latency_positive_and_finite_for_all_splits():
    lat = _latency(np.arange(L + 1))
    assert np.all(lat["total"] > 0) and np.all(np.isfinite(lat["total"]))


def test_latency_components_sum_to_total():
    lat = _latency(np.arange(L + 1))
    parts = sum(lat[k] for k in ("local", "uplink", "gen", "remote", "downlink", "queue"))
    np.testing.assert_allclose(lat["total"], parts)


def test_fully_local_has_no_offload_terms():
    lat = _latency([L])
    for key in ("uplink", "gen", "remote", "downlink", "queue"):
        assert lat[key][0] == 0.0
    assert lat["local"][0] == pytest.approx(W.sum() / (8.0 * 1e9))


def test_raw_offload_has_no_local_compute():
    lat = _latency([0])
    assert lat["local"][0] == 0.0
    assert lat["uplink"][0] == pytest.approx(6e6 * 0.5 / 5e7)
    assert lat["remote"][0] == pytest.approx(W.sum() / 5e10)


def test_zero_uplink_rate_gives_capped_finite_latency():
    lat = _latency([0], rate_ul=0.0)
    assert np.isfinite(lat["total"][0]) and lat["total"][0] == 10.0
