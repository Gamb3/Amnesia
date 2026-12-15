"""Mask: re-score progressively anonymised text; separate look-ahead from distraction.

Δ = metric(original) − metric(masked). Masking removes two things at once:
the model's ability to *recall* the outcome (look-ahead, only possible before
the cutoff) and its *opinions* about a recognisable company (distraction,
present on both sides). So

    look-ahead ≈ Δ_pre − Δ_post        (a difference-in-differences)
    distraction ≈ Δ_post

The same logic cancels the legitimate signal that masking destroys (e.g. the
"20 %" in "revenue up 20 %"), as long as it is destroyed equally on both sides.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from amnesia.data import Dataset
from amnesia.masking import LEVELS, Level, Masker, coverage
from amnesia.metrics import Estimate, FloatArray, cluster_ids, paired_samples
from amnesia.probes.base import (
    ORIGINAL,
    PredictionRequest,
    Predictions,
    Probe,
    ProbeContext,
    original_requests,
)
from amnesia.report import Finding, Severity, TableData

LEVEL_LABELS: dict[str, str] = {
    "entities": "names",
    "dates": "names and dates",
    "numbers": "names, dates and numbers",
}


def variant(level: Level) -> str:
    return f"mask:{level}"


class Mask(Probe):
    """Masking levels are cumulative: entities → +dates → +numbers.

    From the `dates` level on, the predictor is also called with `date=None`,
    since passing the date as an argument would undo the masking.
    """

    name = "Mask"

    def __init__(
        self,
        levels: Sequence[Level] = LEVELS,
        masker: Masker | None = None,
        min_n: int = 200,
        min_coverage: float = 0.8,
    ) -> None:
        unknown = [lv for lv in levels if lv not in LEVELS]
        if unknown or not levels:
            raise ValueError(f"levels must be a non-empty subset of {LEVELS}; got {levels}")
        self.levels: tuple[Level, ...] = tuple(sorted(levels, key=LEVELS.index))
        self.masker = masker or Masker()
        self.min_n = min_n
        self.min_coverage = min_coverage

    def plan(self, ds: Dataset, ctx: ProbeContext) -> list[PredictionRequest]:
        reqs = original_requests(ds)
        for level in self.levels:
            keep_date = level == "entities"
            for it in ds:
                masked = self.masker.mask(it, level).text
                reqs.append(
                    PredictionRequest(it.id, variant(level), masked, it.date if keep_date else None)
                )
        return reqs

    def analyze(self, ds: Dataset, preds: Predictions, ctx: ProbeContext) -> Finding:
        m = ctx.metric
        y, dates = ds.outcomes, ds.dates
        p0 = preds.array(ds, ORIGINAL)
        masked = [preds.array(ds, variant(lv)) for lv in self.levels]
        valid = np.isfinite(p0)
        for pm in masked:
            valid &= np.isfinite(pm)
        all_preds = [p0, *masked]

        def deltas(
            sel: npt.NDArray[np.bool_],
            tag: str,
        ) -> tuple[list[Estimate], list[FloatArray], float]:
            points, samples = paired_samples(
                m,
                [p[sel] for p in all_preds],
                y[sel],
                cluster_ids(dates[sel]),
                ctx.n_boot,
                ctx.rng(self.name, tag),
            )
            n = int(sel.sum())
            ests, diffs = [], []
            for k in range(1, len(all_preds)):
                d = samples[0] - samples[k]
                ests.append(Estimate.from_samples(points[0] - points[k], d, n))
                diffs.append(d)
            return ests, diffs, points[0]

        d_all, _, _ = deltas(valid, "all")
        cov = {
            lv: coverage([self.masker.mask(it, lv) for it in ds], lv).share for lv in self.levels
        }
        warnings = self._coverage_warnings(cov)
        n_nan = int((~valid).sum())
        if n_nan:
            warnings.append(f"{n_nan:,} item(s) lacked a valid prediction at some level; skipped.")

        estimates: dict[str, Estimate] = {
            f"delta_{lv}": e for lv, e in zip(self.levels, d_all, strict=True)
        }
        head = self.levels[-1]

        if ctx.cutoff is None:
            rows = [
                [lv, f"{cov[lv]:.0%}", d.fmt(), "–", "–", "–"]
                for lv, d in zip(self.levels, d_all, strict=True)
            ]
            return Finding(
                probe=self.name,
                headline=f"Δ = {d_all[-1].fmt()}; no cutoff, so no look-ahead split",
                severity=Severity.INCONCLUSIVE,
                interpretation=(
                    "Masking changes the score, but without the model's training cutoff the "
                    "change cannot be split into look-ahead and distraction. Pass model_cutoff."
                ),
                estimates=estimates,
                tables=[self._table(rows)],
                warnings=warnings,
            )

        start, end = np.datetime64(ctx.cutoff.start), np.datetime64(ctx.cutoff.end)
        pre = valid & (dates < start)
        post = valid & (dates > end)
        d_pre, s_pre, m_pre = deltas(pre, "pre")
        d_post, s_post, _ = deltas(post, "post")
        n_pp = int(pre.sum()) + int(post.sum())
        did = [
            Estimate.from_samples(a.value - b.value, sa - sb, n_pp)
            for a, b, sa, sb in zip(d_pre, d_post, s_pre, s_post, strict=True)
        ]
        for lv, a, b, c in zip(self.levels, d_pre, d_post, did, strict=True):
            estimates[f"delta_pre_{lv}"] = a
            estimates[f"delta_post_{lv}"] = b
            estimates[f"lookahead_{lv}"] = c

        rows = [
            [lv, f"{cov[lv]:.0%}", da.fmt(), dp.fmt(), dq.fmt(), dd.fmt()]
            for lv, da, dp, dq, dd in zip(self.levels, d_all, d_pre, d_post, did, strict=True)
        ]
        severity, interp = self._judge(
            did[-1],
            d_post[0],
            int(pre.sum()),
            int(post.sum()),
            m_pre - m.null_value,
            LEVEL_LABELS[head],
            m.label,
        )
        stats: dict[str, float | int | str] = {
            f"coverage_{lv}": round(cov[lv], 4) for lv in self.levels
        }
        stats |= {"n_pre": int(pre.sum()), "n_post": int(post.sum()), "headline_level": head}
        return Finding(
            probe=self.name,
            headline=(
                f"Δ_pre {d_pre[-1].value:+.3f} · Δ_post {d_post[-1].value:+.3f} · "
                f"look-ahead ≈ {did[-1].fmt()}"
            ),
            severity=severity,
            interpretation=interp,
            estimates=estimates,
            stats=stats,
            tables=[self._table(rows)],
            warnings=warnings,
        )

    def _judge(
        self,
        did: Estimate,
        distraction: Estimate,
        n_pre: int,
        n_post: int,
        edge_pre: float,
        level: str,
        metric: str,
    ) -> tuple[Severity, str]:
        if n_pre < self.min_n or n_post < self.min_n:
            return Severity.INCONCLUSIVE, (
                f"Too few items to split by cutoff: {n_pre:,} before, {n_post:,} after "
                f"(need ≥ {self.min_n:,} on each side)."
            )
        dist = ""
        if distraction.excludes_zero:
            sign = "helps" if distraction.value > 0 else "hurts"
            dist = (
                f" Masking names also changes the score after the cutoff (Δ_post at the entities "
                f"level {distraction.fmt()}): the model's opinions about the companies "
                f"themselves {sign} its {metric} on both sides of the cutoff (distraction)."
            )
        if did.excludes_zero and did.value > 0:
            big = did.value >= max(0.02, 0.25 * abs(edge_pre))
            return (Severity.HIGH if big else Severity.MEDIUM), (
                f"Masking costs much more {metric} before the cutoff than after: look-ahead ≈ "
                f"{did.value:+.3f} with {level} masked. The model was using what it "
                f"remembered about these events, not just the text." + dist
            )
        if did.excludes_zero and did.value < 0:
            return Severity.LOW, (
                f"Masking costs more {metric} after the cutoff than before ({did.value:+.3f}). "
                "That is not a look-ahead signature." + dist
            )
        half = did.width / 2
        if half > max(abs(edge_pre), 0.05):
            return Severity.INCONCLUSIVE, (
                f"No significant look-ahead, but the estimate is too imprecise to rule it out "
                f"(± {half:.3f}). More data on both sides of the cutoff is needed." + dist
            )
        return Severity.OK, (
            f"Masking affects {metric} about equally before and after the cutoff "
            f"(look-ahead ≈ {did.fmt()}), so there is no sign the model recalls outcomes." + dist
        )

    def _coverage_warnings(self, cov: dict[Level, float]) -> list[str]:
        out = []
        if "entities" in cov and cov["entities"] < self.min_coverage:
            out.append(
                f"Entity masking changed only {cov['entities']:.0%} of items. Masking can't "
                "remove what it can't find: add aliases (brands, CEO names, HQ city) and check "
                "that `entity` matches how the text names the company."
            )
        return out

    @staticmethod
    def _table(rows: list[list[str]]) -> TableData:
        return TableData(
            title="Δ = metric(original) − metric(masked), by masking level",
            columns=["level", "coverage", "Δ all", "Δ pre", "Δ post", "look-ahead (Δpre−Δpost)"],
            rows=rows,
        )
