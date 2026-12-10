"""Energy model tests (Eq. (9))."""

import numpy as np
import pytest

from environment import energy

BASE = dict(eta_loc=8.0, kappa_chip=1e-27, p_idle_w=0.5, slot_s=1.0)


def _energy(offload, local_flops=5e8, f=1e9, r=10.0, p_comm=0.4, p_sens=0.1, t_ul=0.02, **kw):
    n = len(offload)
    return energy.compute_energy(
        local_flops=np.full(n, local_flops), offload=np.asarray(offload), f_loc=np.full(n, f),
        r=np.full(n, r), p_comm=np.full(n, p_comm), p_sens=np.full(n, p_sens),
        uplink_time_s=np.full(n, t_ul), **{**BASE, **kw})


def test_energy_matches_eq9_components():
    e = _energy([True])
    frames = 10.0
    assert e["local"][0] == pytest.approx(frames * 5e8 / 8.0 * 1e-27 * 1e18)
    assert e["comm"][0] == pytest.approx(frames * 0.4 * 0.02)
    assert e["sens"][0] == pytest.approx(frames * 0.1 / 10.0)
    assert e["idle"][0] == pytest.approx(0.5)
    assert e["total"][0] == pytest.approx(e["local"][0] + e["comm"][0] + e["sens"][0] + 0.5)


def test_energy_positive_and_finite():
    e = _energy([True, False])
    assert np.all(e["total"] > 0) and np.all(np.isfinite(e["total"]))


def test_fully_local_has_no_comm_or_literal_sensing_energy():
    e = _energy([False])
    assert e["comm"][0] == 0.0 and e["sens"][0] == 0.0


def test_sensing_energy_always_flag():
    e = _energy([False], sensing_energy_always=True)
    assert e["sens"][0] == pytest.approx(10.0 * 0.1 / 10.0)


def test_raw_offload_has_no_local_compute_energy():
    e = _energy([True], local_flops=0.0)
    assert e["local"][0] == 0.0 and e["total"][0] > e["idle"][0]


def test_local_energy_scales_with_frequency_squared():
    lo, hi = _energy([False], f=1e9), _energy([False], f=2e9)
    assert hi["local"][0] == pytest.approx(4.0 * lo["local"][0])
