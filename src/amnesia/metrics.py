"""Metrics and bootstrap confidence intervals.

Bootstrap design: a resample is represented as a vector of non-negative integer
weights (how many times each item was drawn). Item-level and cluster-level
(by date) resampling then differ only in how the weights are drawn, and every
metric is computed on a whole (B × n) weight matrix at once. Spearman under
weights uses weighted mid-ranks, which equal the ranks of the expanded
resample exactly, ties included.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict
from scipy import stats

FloatArray = npt.NDArray[np.float64]
Weights = npt.NDArray[np.float64]  # shape (B, n)

_CHUNK = 256  # bootstrap rows processed at once; bounds memory at ~_CHUNK × n floats per temp


class Estimate(BaseModel):
    """A point estimate with a percentile bootstrap confidence interval."""

    model_config = ConfigDict(frozen=True)

    value: float
    ci_low: float
    ci_high: float
    n: int
    level: float = 0.95

    @property
    def excludes_zero(self) -> bool:
        return self.ci_low > 0 or self.ci_high < 0

    @property
    def width(self) -> float:
        return self.ci_high - self.ci_low

    @classmethod
    def from_samples(
        cls, value: float, samples: FloatArray, n: int, level: float = 0.95
    ) -> Estimate:
        finite = samples[np.isfinite(samples)]
        if finite.size == 0 or not math.isfinite(value):
            return cls(value=value, ci_low=math.nan, ci_high=math.nan, n=n, level=level)
        a = (1 - level) / 2
        lo, hi = np.quantile(finite, [a, 1 - a])
        return cls(value=value, ci_low=float(lo), ci_high=float(hi), n=n, level=level)

    def fmt(self, digits: int = 3) -> str:
        if not math.isfinite(self.value):
            return "n/a"
        return f"{self.value:+.{digits}f} [{self.ci_low:+.{digits}f}, {self.ci_high:+.{digits}f}]"


@runtime_checkable
class Metric(Protocol):
    name: str
    higher_is_better: bool
    null_value: float  # value of a skill-less predictor (0 for IC, 0.5 for hit rate)
    label: str  # for humans: "IC", "hit rate"

    def batch(self, pred: FloatArray, y: FloatArray, w: Weights) -> FloatArray:
        """Metric under each row of weights `w` (shape B × n). Returns shape (B,)."""
        ...


def evaluate(metric: Metric, pred: FloatArray, y: FloatArray) -> float:
    """Metric on the unweighted sample."""
    if pred.size == 0:
        return math.nan
    return float(metric.batch(pred, y, np.ones((1, pred.size)))[0])


def _weighted_midranks(x: FloatArray, w: Weights) -> Weights:
    """Mid-ranks of x in each weighted resample. x: (n,), w: (B, n) -> (B, n)."""
    order = np.argsort(x, kind="stable")
    xs = x[order]
    ws = w[:, order]
    # boundaries of tie groups in sorted order
    starts = np.flatnonzero(np.r_[True, xs[1:] != xs[:-1]])
    group_w = np.add.reduceat(ws, starts, axis=1)  # (B, G)
    before = np.cumsum(group_w, axis=1) - group_w
    mid = before + (group_w + 1.0) / 2.0
    group_of_sorted = np.repeat(np.arange(starts.size), np.diff(np.r_[starts, xs.size]))
    ranks_sorted = mid[:, group_of_sorted]
    out: Weights = np.empty_like(ranks_sorted)
    out[:, order] = ranks_sorted
    return out


def _weighted_pearson(a: Weights, b: Weights, w: Weights) -> FloatArray:
    sw = w.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ma = (w * a).sum(axis=1) / sw
        mb = (w * b).sum(axis=1) / sw
        da = a - ma[:, None]
        db = b - mb[:, None]
        cov = (w * da * db).sum(axis=1)
        va = (w * da * da).sum(axis=1)
        vb = (w * db * db).sum(axis=1)
        r = cov / np.sqrt(va * vb)
    result: FloatArray = np.where((va > 0) & (vb > 0), r, np.nan)
    return result


class SpearmanIC:
    """Spearman rank correlation between prediction and outcome (pooled)."""

    name = "ic"
    label = "IC"
    higher_is_better = True
    null_value = 0.0

    def batch(self, pred: FloatArray, y: FloatArray, w: Weights) -> FloatArray:
        out = np.empty(w.shape[0])
        for s in range(0, w.shape[0], _CHUNK):
            wc = w[s : s + _CHUNK]
            out[s : s + _CHUNK] = _weighted_pearson(
                _weighted_midranks(pred, wc), _weighted_midranks(y, wc), wc
            )
        return out

    def batch_many(
        self, preds: Sequence[FloatArray], y: FloatArray, w: Weights
    ) -> list[FloatArray]:
        """Several predictions of the same items under the same weights; ranks y once."""
        outs = [np.empty(w.shape[0]) for _ in preds]
        for s in range(0, w.shape[0], _CHUNK):
            wc = w[s : s + _CHUNK]
            ry = _weighted_midranks(y, wc)
            for out, p in zip(outs, preds, strict=True):
                out[s : s + _CHUNK] = _weighted_pearson(_weighted_midranks(p, wc), ry, wc)
        return outs


class HitRate:
    """Share of items where sign(prediction) == sign(outcome). Zero predictions are skipped."""

    name = "hit_rate"
    label = "hit rate"
    higher_is_better = True
    null_value = 0.5

    def batch(self, pred: FloatArray, y: FloatArray, w: Weights) -> FloatArray:
        active = (pred != 0) & (y != 0)
        hit = (np.sign(pred) == np.sign(y)) & active
        with np.errstate(invalid="ignore", divide="ignore"):
            res: FloatArray = (w * hit).sum(axis=1) / (w * active).sum(axis=1)
        return res


METRICS: dict[str, type[SpearmanIC] | type[HitRate]] = {"ic": SpearmanIC, "hit_rate": HitRate}


def get_metric(metric: str | Metric) -> Metric:
    if isinstance(metric, str):
        try:
            return METRICS[metric]()
        except KeyError:
            raise ValueError(f"unknown metric {metric!r}; choose from {sorted(METRICS)}") from None
    return metric


# ---------------------------------------------------------------- resampling


def cluster_ids(dates: npt.NDArray[np.datetime64], min_clusters: int = 30) -> npt.NDArray[np.intp]:
    """Cluster items by date when there are enough dates; otherwise every item is its own cluster.

    Items published on the same day share that day's market shock, so resampling
    single items would understate CI width.
    """
    uniq, inv = np.unique(dates, return_inverse=True)
    if uniq.size >= min_clusters:
        return np.asarray(inv, dtype=np.intp)
    return np.arange(dates.size, dtype=np.intp)


def draw_weights(clusters: npt.NDArray[np.intp], n_boot: int, rng: np.random.Generator) -> Weights:
    """Bootstrap weights (n_boot × n) resampling whole clusters with replacement."""
    k = int(np.max(clusters)) + 1 if clusters.size else 0
    if k == 0:
        return np.zeros((n_boot, 0))
    counts = rng.multinomial(k, np.full(k, 1.0 / k), size=n_boot).astype(np.float64)
    return counts[:, clusters]


def estimate(
    metric: Metric,
    pred: FloatArray,
    y: FloatArray,
    clusters: npt.NDArray[np.intp],
    n_boot: int,
    rng: np.random.Generator,
) -> tuple[Estimate, FloatArray]:
    """Metric with bootstrap CI. Also returns the bootstrap samples for composing contrasts."""
    if pred.size < 3:
        return Estimate(value=math.nan, ci_low=math.nan, ci_high=math.nan, n=int(pred.size)), (
            np.full(n_boot, np.nan)
        )
    w = draw_weights(clusters, n_boot, rng)
    samples = metric.batch(pred, y, w)
    return Estimate.from_samples(evaluate(metric, pred, y), samples, int(pred.size)), samples


def paired_samples(
    metric: Metric,
    preds: Sequence[FloatArray],
    y: FloatArray,
    clusters: npt.NDArray[np.intp],
    n_boot: int,
    rng: np.random.Generator,
) -> tuple[list[float], list[FloatArray]]:
    """Point values and bootstrap samples for several predictions of the SAME items,
    under the same resamples (so their differences are paired)."""
    if y.size < 3:
        nan = np.full(n_boot, np.nan)
        return [math.nan] * len(preds), [nan for _ in preds]
    w = draw_weights(clusters, n_boot, rng)
    points = [evaluate(metric, p, y) for p in preds]
    many = getattr(metric, "batch_many", None)
    if callable(many):
        return points, list(many(preds, y, w))
    return points, [metric.batch(p, y, w) for p in preds]


# ---------------------------------------------------------------- power


def min_detectable_diff(n_a: int, n_b: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest difference in rank IC between two independent groups detectable at the given
    power (two-sided). Fisher-z approximation with the Spearman variance factor 1.06;
    for the small ICs typical in finance, z ≈ r."""
    if n_a <= 3 or n_b <= 3:
        return math.inf
    z = float(stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power))
    return z * math.sqrt(1.06 / (n_a - 3) + 1.06 / (n_b - 3))
