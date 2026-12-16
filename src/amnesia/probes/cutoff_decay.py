"""CutoffDecay: does the signal get worse once the model can no longer know the outcome?"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import numpy.typing as npt
from scipy import stats

from amnesia.data import Dataset
from amnesia.metrics import Estimate, cluster_ids, estimate, evaluate
from amnesia.probes.base import (
    ORIGINAL,
    PredictionRequest,
    Predictions,
    Probe,
    ProbeContext,
    original_requests,
)
from amnesia.report import Finding, Severity, TableData

_Z_POWER = float(stats.norm.ppf(0.975) + stats.norm.ppf(0.8))  # two-sided 5 %, 80 % power


class CutoffDecay(Probe):
    """Compare the metric before vs after the model's training cutoff.

    Items inside the cutoff range are excluded from the headline comparison:
    we don't know which side of the cutoff they are on. A curve over a grid of
    candidate cutoffs is reported alongside, because cutoffs are fuzzy.

    Decay alone is not proof of leakage: ordinary alpha decay or a regime
    change looks the same. Pair it with `Mask`, whose difference-in-differences
    separates look-ahead from distraction.
    """

    name = "CutoffDecay"

    def __init__(self, grid_points: int = 9, min_n: int = 200, margin_days: int | None = None):
        if grid_points < 1:
            raise ValueError("grid_points must be ≥ 1")
        self.grid_points = grid_points
        self.min_n = min_n
        self.margin_days = margin_days

    def plan(self, ds: Dataset, ctx: ProbeContext) -> list[PredictionRequest]:
        return original_requests(ds)

    def analyze(self, ds: Dataset, preds: Predictions, ctx: ProbeContext) -> Finding:
        m = ctx.metric
        if ctx.cutoff is None:
            return Finding(
                probe=self.name,
                headline="no model cutoff given",
                severity=Severity.INCONCLUSIVE,
                interpretation="CutoffDecay needs the model's training cutoff (a date or a range).",
            )
        p = preds.array(ds, ORIGINAL)
        y, dates = ds.outcomes, ds.dates
        valid = np.isfinite(p)
        start, end = np.datetime64(ctx.cutoff.start), np.datetime64(ctx.cutoff.end)
        pre = valid & (dates < start)
        post = valid & (dates > end)
        n_amb = int((valid & ~pre & ~post).sum())

        e_pre, s_pre = estimate(
            m, p[pre], y[pre], cluster_ids(dates[pre]), ctx.n_boot, ctx.rng(self.name, "pre")
        )
        e_post, s_post = estimate(
            m, p[post], y[post], cluster_ids(dates[post]), ctx.n_boot, ctx.rng(self.name, "post")
        )
        diff_samples = s_pre - s_post
        decay = Estimate.from_samples(e_pre.value - e_post.value, diff_samples, e_pre.n + e_post.n)
        finite = diff_samples[np.isfinite(diff_samples)]
        mde = _Z_POWER * float(np.std(finite)) if finite.size else float("inf")
        edge_pre = e_pre.value - m.null_value

        severity, interp = self._judge(e_pre, e_post, decay, mde, edge_pre, m.label)
        warnings: list[str] = []
        if n_amb:
            warnings.append(
                f"{n_amb:,} item(s) fall inside the cutoff range {ctx.cutoff} and are excluded "
                "from the before/after comparison."
            )
        if ctx.cutoff.is_point:
            warnings.append(
                "A single cutoff date was given. Training cutoffs are fuzzy; prefer a range."
            )
        n_nan = int((~valid).sum())
        if n_nan:
            warnings.append(
                f"{n_nan:,} prediction(s) were missing or unparseable and were skipped."
            )

        return Finding(
            probe=self.name,
            headline=(
                f"{m.label} {e_pre.value:.3f} → {e_post.value:.3f} after cutoff, "
                f"decay {decay.fmt()}"
            ),
            severity=severity,
            interpretation=interp,
            estimates={"pre_cutoff": e_pre, "post_cutoff": e_post, "decay": decay},
            stats={
                "n_pre": e_pre.n,
                "n_post": e_post.n,
                "n_in_cutoff_range": n_amb,
                "min_detectable_decay": round(mde, 4),
            },
            tables=[self._curve(ds, p, valid, ctx)],
            warnings=warnings,
        )

    def _judge(
        self,
        e_pre: Estimate,
        e_post: Estimate,
        decay: Estimate,
        mde: float,
        edge_pre: float,
        metric: str,
    ) -> tuple[Severity, str]:
        if e_pre.n < self.min_n or e_post.n < self.min_n:
            return Severity.INCONCLUSIVE, (
                f"Too few items to compare: {e_pre.n:,} before and {e_post.n:,} after the cutoff "
                f"(need ≥ {self.min_n:,} on each side). Add post-cutoff data or widen the window."
            )
        sens = (
            f"With this sample, a decay smaller than about {mde:.3f} would usually go undetected."
        )
        if decay.excludes_zero and decay.value > 0:
            rel = decay.value / abs(edge_pre) if edge_pre else float("inf")
            sev = Severity.HIGH if rel >= 0.5 else Severity.MEDIUM if rel >= 0.25 else Severity.LOW
            return sev, (
                f"The {metric} falls by {decay.value:.3f} after the cutoff, {rel:.0%} of the "
                "pre-cutoff edge, and the confidence interval excludes zero. That is the "
                "signature of a model that knew the outcomes it was asked to predict. Ordinary "
                "alpha decay or a regime change can look the same, so check Mask's look-ahead "
                "estimate before concluding."
            )
        if decay.excludes_zero and decay.value < 0:
            return Severity.LOW, (
                f"The {metric} is higher after the cutoff than before ({-decay.value:.3f}). "
                "That is not a leakage signature; it may be a regime change or noise."
            )
        if not e_pre.excludes_zero and abs(edge_pre) < mde:
            return Severity.OK, (
                f"There is no significant pre-cutoff edge ({metric} {e_pre.fmt()}), so there is "
                f"nothing for leakage to inflate. {sens}"
            )
        if mde > abs(edge_pre):
            return Severity.INCONCLUSIVE, (
                f"No significant decay, but the post-cutoff sample is too small to tell: the "
                f"smallest detectable decay ({mde:.3f}) exceeds the whole pre-cutoff edge "
                f"({edge_pre:.3f}). More post-cutoff data is needed."
            )
        return Severity.OK, f"No significant change in {metric} across the cutoff. {sens}"

    def _curve(
        self,
        ds: Dataset,
        p: npt.NDArray[np.float64],
        valid: npt.NDArray[np.bool_],
        ctx: ProbeContext,
    ) -> TableData:
        assert ctx.cutoff is not None
        width = (ctx.cutoff.end - ctx.cutoff.start).days
        margin = self.margin_days if self.margin_days is not None else max(60, width // 2)
        lo = ctx.cutoff.start - timedelta(days=margin)
        hi = ctx.cutoff.end + timedelta(days=margin)
        # Keep every candidate cutoff inside the data, with at least `min_n` items on each
        # side (or half the data, if smaller): otherwise a row is empty or pure noise.
        days = np.sort(ds.dates[valid].astype("datetime64[D]"))
        rows: list[list[str]] = []
        if days.size:
            k = max(1, min(self.min_n, days.size // 2))
            lo = max(lo, days[k - 1].item() + timedelta(days=1))
            hi = min(hi, days[-k].item())
        if not days.size or hi < lo:
            return TableData(
                title="Cutoff sweep (point estimates)",
                columns=["candidate cutoff", "before", "n", "after", "n", "decay"],
                rows=rows,
            )
        steps = max(self.grid_points - 1, 1)
        grid = sorted(
            {lo + timedelta(days=round(i * (hi - lo).days / steps)) for i in range(steps + 1)}
        )
        for c in grid:
            cd = np.datetime64(c)
            before = valid & (ds.dates < cd)
            after = valid & (ds.dates >= cd)
            mb = evaluate(ctx.metric, p[before], ds.outcomes[before])
            ma = evaluate(ctx.metric, p[after], ds.outcomes[after])
            rows.append(
                [
                    c.isoformat(),
                    _fmt(mb, "{:.3f}"),
                    f"{int(before.sum()):,}",
                    _fmt(ma, "{:.3f}"),
                    f"{int(after.sum()):,}",
                    _fmt(mb - ma, "{:+.3f}"),
                ]
            )
        return TableData(
            title="Cutoff sweep (point estimates)",
            columns=["candidate cutoff", "before", "n", "after", "n", "decay"],
            rows=rows,
        )


def _fmt(x: float, spec: str) -> str:
    return spec.format(x) if np.isfinite(x) else "—"
