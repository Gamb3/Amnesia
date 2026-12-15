from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from amnesia.metrics import (
    Estimate,
    HitRate,
    SpearmanIC,
    cluster_ids,
    draw_weights,
    estimate,
    evaluate,
    get_metric,
    min_detectable_diff,
    paired_samples,
)


@pytest.fixture
def xy() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.integers(-2, 3, 400).astype(float)  # heavy ties, like lexicon scores
    y = 0.3 * x + rng.standard_normal(400)
    return x, y


def test_spearman_matches_scipy(xy: tuple[np.ndarray, np.ndarray]) -> None:
    x, y = xy
    assert evaluate(SpearmanIC(), x, y) == pytest.approx(stats.spearmanr(x, y).statistic)


def test_weighted_spearman_equals_expanded_resample(xy: tuple[np.ndarray, np.ndarray]) -> None:
    x, y = xy
    rng = np.random.default_rng(1)
    for _ in range(5):
        idx = rng.integers(0, x.size, x.size)
        w = np.bincount(idx, minlength=x.size).astype(float)[None, :]
        got = SpearmanIC().batch(x, y, w)[0]
        assert got == pytest.approx(stats.spearmanr(x[idx], y[idx]).statistic)


def test_batch_many_matches_batch(xy: tuple[np.ndarray, np.ndarray]) -> None:
    x, y = xy
    w = draw_weights(np.arange(x.size), 50, np.random.default_rng(2))
    m = SpearmanIC()
    a, b = m.batch_many([x, -x], y, w)
    np.testing.assert_allclose(a, m.batch(x, y, w))
    np.testing.assert_allclose(b, -a)


def test_hit_rate() -> None:
    p = np.array([1.0, -1.0, 0.0, 2.0])
    y = np.array([0.5, 0.2, 0.1, 0.3])
    assert evaluate(HitRate(), p, y) == pytest.approx(2 / 3)  # zero prediction skipped


def test_get_metric() -> None:
    assert get_metric("ic").name == "ic"
    with pytest.raises(ValueError, match="unknown metric"):
        get_metric("sharpe")


def test_bootstrap_se_close_to_theory() -> None:
    rng = np.random.default_rng(3)
    n = 2000
    x, y = rng.standard_normal(n), rng.standard_normal(n)
    est, samples = estimate(SpearmanIC(), x, y, np.arange(n), 1000, rng)
    assert est.ci_low < 0 < est.ci_high
    assert np.std(samples) == pytest.approx(1 / math.sqrt(n), rel=0.2)


def test_cluster_bootstrap_is_wider_with_shared_shocks() -> None:
    rng = np.random.default_rng(4)
    days = np.repeat(np.arange(100), 20)
    shock = rng.standard_normal(100)[days]
    x = shock + 0.5 * rng.standard_normal(days.size)
    y = shock + 0.5 * rng.standard_normal(days.size)
    dates = np.datetime64("2024-01-01") + days.astype("timedelta64[D]")
    item = estimate(SpearmanIC(), x, y, np.arange(days.size), 400, np.random.default_rng(0))[0]
    clus = estimate(SpearmanIC(), x, y, cluster_ids(dates), 400, np.random.default_rng(0))[0]
    assert clus.width > 1.5 * item.width


def test_cluster_ids_falls_back_to_items() -> None:
    dates = np.array(["2024-01-01"] * 10, dtype="datetime64[D]")
    assert cluster_ids(dates).tolist() == list(range(10))


def test_draw_weights_sum_to_n_for_item_clusters() -> None:
    w = draw_weights(np.arange(30), 7, np.random.default_rng(0))
    assert w.shape == (7, 30)
    assert (w.sum(axis=1) == 30).all()


def test_paired_samples_cancel_shared_noise(xy: tuple[np.ndarray, np.ndarray]) -> None:
    x, y = xy
    pts, samples = paired_samples(
        SpearmanIC(), [x, x], y, np.arange(x.size), 200, np.random.default_rng(0)
    )
    assert pts[0] == pts[1]
    np.testing.assert_array_equal(samples[0] - samples[1], 0.0)


def test_estimate_helpers() -> None:
    e = Estimate.from_samples(0.1, np.array([0.05, 0.1, 0.15, np.nan]), n=10)
    assert e.excludes_zero
    assert "+0.100" in e.fmt()
    assert Estimate.from_samples(math.nan, np.array([1.0]), 1).fmt() == "n/a"


def test_tiny_sample_gives_nan() -> None:
    e, _ = estimate(SpearmanIC(), np.ones(2), np.ones(2), np.arange(2), 10, np.random.default_rng())
    assert math.isnan(e.value)


def test_min_detectable_diff() -> None:
    assert min_detectable_diff(1000, 1000) < min_detectable_diff(200, 200)
    assert min_detectable_diff(3, 100) == math.inf
