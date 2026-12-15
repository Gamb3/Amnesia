"""The most important tests in the project: the probes must flag a model that remembers
the future, clear one that doesn't, and not confuse name effects with look-ahead."""

from __future__ import annotations

import warnings

import pandas as pd
import pytest

from amnesia import Audit, AuditReport, Severity
from amnesia.predictors import FakeDistractedModel, FakeHonestModel, FakeLeakyModel
from amnesia.synthetic import make_demo_dataset

FLAGGED = (Severity.MEDIUM, Severity.HIGH)


def audit(model: object, df: pd.DataFrame, seed: int = 0) -> AuditReport:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Audit(model, df, df.attrs["cutoff"], n_boot=600, seed=seed, progress=False).run()


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return make_demo_dataset(n_items=4000, seed=0)


def test_leaky_model_is_flagged(df: pd.DataFrame) -> None:
    r = audit(FakeLeakyModel.from_dataset(df), df)
    assert r.severity == Severity.HIGH
    assert r.finding("CutoffDecay").severity == Severity.HIGH
    mask = r.finding("Mask")
    assert mask.severity == Severity.HIGH
    la = mask.estimates["lookahead_numbers"]
    assert la.value > 0.1
    assert la.ci_low > 0
    assert "overstated" in r.verdict


def test_honest_model_is_cleared(df: pd.DataFrame) -> None:
    r = audit(FakeHonestModel(), df)
    assert r.severity == Severity.OK
    for f in r.findings:
        assert f.severity not in FLAGGED
    la = r.finding("Mask").estimates["lookahead_numbers"]
    assert la.ci_low <= 0 <= la.ci_high


def test_distraction_is_not_mistaken_for_lookahead(df: pd.DataFrame) -> None:
    r = audit(FakeDistractedModel.from_dataset(df), df)
    mask = r.finding("Mask")
    assert mask.severity not in FLAGGED
    la = mask.estimates["lookahead_numbers"]
    assert la.ci_low <= 0 <= la.ci_high


def test_unmasked_aliases_let_recall_leak_through() -> None:
    full = make_demo_dataset(n_items=4000, seed=0)
    no_alias = make_demo_dataset(n_items=4000, seed=0, include_aliases=False)
    leaky = FakeLeakyModel.from_dataset(full)  # the model knows the aliases either way
    la_full = audit(leaky, full).finding("Mask").estimates["lookahead_numbers"].value
    la_partial = audit(leaky, no_alias).finding("Mask").estimates["lookahead_numbers"].value
    assert la_partial < la_full  # weaker masking recovers less of the leak


@pytest.mark.slow
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_across_seeds(seed: int) -> None:
    df = make_demo_dataset(n_items=4000, seed=seed)
    leaky = audit(FakeLeakyModel.from_dataset(df), df, seed)
    honest = audit(FakeHonestModel(), df, seed)
    distracted = audit(FakeDistractedModel.from_dataset(df), df, seed)
    assert leaky.severity == Severity.HIGH
    assert honest.finding("Mask").severity == Severity.OK
    assert honest.severity not in FLAGGED
    assert distracted.finding("Mask").severity not in FLAGGED
