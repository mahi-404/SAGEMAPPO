"""AoI recursion tests (Eq. (15))."""

import numpy as np
import pytest

from environment.aoi import update_aoi


def test_success_resets_age_to_latency():
    out = update_aoi(np.array([0.9]), np.array([0.04]), np.array([1.0]), 1.0)
    assert out[0] == pytest.approx(0.04)


def test_failure_grows_by_one_slot():
    out = update_aoi(np.array([0.9]), np.array([0.2]), np.array([0.0]), 1.0)
    assert out[0] == pytest.approx(1.9)


def test_vectorised_mixed_outcomes():
    out = update_aoi(np.array([0.5, 0.5, 2.0]), np.array([0.1, 0.1, 0.3]),
                     np.array([1.0, 0.0, 1.0]), 0.5)
    np.testing.assert_allclose(out, [0.1, 1.0, 0.3])


def test_aoi_nonnegative_over_sequence():
    aoi, rng = np.array([1.0]), np.random.default_rng(0)
    for _ in range(200):
        aoi = update_aoi(aoi, np.array([0.05]), (rng.random(1) < 0.5).astype(float), 1.0)
        assert aoi[0] >= 0.0
