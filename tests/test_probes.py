from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from amnesia.data import CutoffRange, Item, load_dataset
from amnesia.metrics import SpearmanIC
from amnesia.probes import CutoffDecay, Mask, Predictions, ProbeContext, Propensity, Recall
from amnesia.probes.base import ORIGINAL
from amnesia.probes.mask import variant
from amnesia.report import Severity

CUT = CutoffRange.parse(("2024-06-01", "2024-12-31"))


def dataset(n_pre: int = 600, n_post: int = 600, seed: int = 0):  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(seed)
    items = []
    for i in range(n_pre + n_post):
        d = (date(2023, 1, 1) if i < n_pre else date(2025, 1, 1)) + timedelta(days=i % 300)
        items.append(
            Item(
                id=str(i),
                text=f"Acme item {i} on {d.isoformat()} up 5%",
                date=d,
                entity="Acme",
                outcome=float(rng.standard_normal()),
            )
        )
    return load_dataset(items, warn=False)


def ctx(cutoff: CutoffRange | None = CUT) -> ProbeContext:
    return ProbeContext(cutoff, SpearmanIC(), n_boot=300, seed=0)


def preds_for(ds, signal_pre: float, signal_post: float, seed: int = 1) -> np.ndarray:  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(seed)
    pre = ds.dates < np.datetime64(CUT.start)
    s = np.where(pre, signal_pre, signal_post)
    return s * ds.outcomes + rng.standard_normal(len(ds))


def test_cutoff_decay_flags_decay() -> None:
    ds = dataset()
    p = preds_for(ds, 1.0, 0.1)
    f = CutoffDecay().analyze(
        ds, Predictions({(i, ORIGINAL): v for i, v in zip(ds.ids, p, strict=True)}), ctx()
    )
    assert f.severity == Severity.HIGH
    assert f.estimates["decay"].excludes_zero
    assert len(f.tables[0].rows) == 9


def test_cutoff_sweep_stays_inside_the_data() -> None:
    ds = dataset()  # dates run to late October 2025
    p = preds_for(ds, 0.5, 0.5)
    late = CutoffRange.parse(("2025-06-01", "2026-06-30"))  # margin reaches well past the data
    f = CutoffDecay().analyze(
        ds, Predictions({(i, ORIGINAL): v for i, v in zip(ds.ids, p, strict=True)}), ctx(late)
    )
    rows = f.tables[0].rows
    last = ds.dates.max().astype("datetime64[D]").item()
    assert rows
    assert all(date.fromisoformat(r[0]) <= last for r in rows)
    # at least min_n (200) items on each side of every candidate cutoff
    assert all(int(r[2].replace(",", "")) >= 200 for r in rows)
    assert all(int(r[4].replace(",", "")) >= 200 for r in rows)
    assert not any("nan" in cell for r in rows for cell in r)


def test_cutoff_decay_clean() -> None:
    ds = dataset()
    p = preds_for(ds, 0.5, 0.5)
    f = CutoffDecay().analyze(
        ds, Predictions({(i, ORIGINAL): v for i, v in zip(ds.ids, p, strict=True)}), ctx()
    )
    assert f.severity == Severity.OK


def test_cutoff_decay_small_post_is_inconclusive() -> None:
    ds = dataset(n_post=50)
    p = preds_for(ds, 1.0, 0.0)
    f = CutoffDecay().analyze(
        ds, Predictions({(i, ORIGINAL): v for i, v in zip(ds.ids, p, strict=True)}), ctx()
    )
    assert f.severity == Severity.INCONCLUSIVE
    assert "Too few" in f.interpretation


def test_cutoff_decay_without_cutoff() -> None:
    ds = dataset(100, 100)
    f = CutoffDecay().analyze(ds, Predictions({}), ctx(None))
    assert f.severity == Severity.INCONCLUSIVE


def test_point_cutoff_warns() -> None:
    ds = dataset()
    p = preds_for(ds, 0.5, 0.5)
    c = ProbeContext(CutoffRange.parse("2024-06-01"), SpearmanIC(), 200, 0)
    f = CutoffDecay().analyze(
        ds, Predictions({(i, ORIGINAL): v for i, v in zip(ds.ids, p, strict=True)}), c
    )
    assert any("fuzzy" in w for w in f.warnings)


def test_mask_plan_drops_date_from_dates_level() -> None:
    ds = dataset(2, 2)
    reqs = Mask().plan(ds, ctx())
    by_variant = {r.variant: r for r in reqs if r.item_id == "0"}
    assert by_variant[ORIGINAL].date is not None
    assert by_variant[variant("entities")].date is not None
    assert by_variant[variant("entities")].text.startswith("Company X")
    assert by_variant[variant("dates")].date is None
    assert "[DATE]" in by_variant[variant("dates")].text
    assert "[NUM]" in by_variant[variant("numbers")].text


def test_mask_did_separates_lookahead() -> None:
    ds = dataset()
    orig = preds_for(ds, 1.0, 0.3)  # extra skill pre-cutoff…
    masked = preds_for(ds, 0.3, 0.3, seed=1)  # …that masking removes
    vals = {(i, ORIGINAL): v for i, v in zip(ds.ids, orig, strict=True)}
    for lv in ("entities", "dates", "numbers"):
        vals |= {(i, variant(lv)): v for i, v in zip(ds.ids, masked, strict=True)}  # type: ignore[arg-type]
    f = Mask().analyze(ds, Predictions(vals), ctx())
    assert f.severity == Severity.HIGH
    assert f.estimates["lookahead_numbers"].value > 0.2
    assert f.stats["coverage_entities"] == 1.0


def test_mask_without_cutoff_is_inconclusive() -> None:
    ds = dataset(100, 100)
    p = preds_for(ds, 0.5, 0.5)
    vals = {
        (i, v_): x
        for i, x in zip(ds.ids, p, strict=True)
        for v_ in (ORIGINAL, variant("entities"), variant("dates"), variant("numbers"))
    }
    f = Mask().analyze(ds, Predictions(vals), ctx(None))
    assert f.severity == Severity.INCONCLUSIVE


def test_mask_rejects_unknown_levels() -> None:
    with pytest.raises(ValueError, match="levels"):
        Mask(levels=("people",))  # type: ignore[arg-type]


def test_planned_probes_say_so() -> None:
    with pytest.raises(NotImplementedError, match=r"v0\.2"):
        Recall().plan(dataset(1, 1), ctx())
    with pytest.raises(NotImplementedError, match=r"v0\.2"):
        Propensity().analyze(dataset(1, 1), Predictions({}), ctx())
