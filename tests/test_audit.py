from __future__ import annotations

import threading
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from amnesia import Audit, AuditError, BudgetExceeded, Pricing, probes
from amnesia.cache import SQLiteCache, cache_key
from amnesia.predictors import FakeHonestModel, Prediction
from amnesia.predictors.fakes import lexicon_score

CUT = ("2024-06-01", "2024-12-31")


class Counting:
    """A paid-looking predictor that counts calls and reports token usage."""

    is_free = False
    max_tokens = 4

    def __init__(self, fail_every: int = 0, tokens_in: int | None = None) -> None:
        self.tokens_in = tokens_in  # None: report what the chars/4 estimate expects
        self.calls = 0
        self.tokens_total = 0
        self.lock = threading.Lock()
        self.fail_every = fail_every

    def fingerprint(self) -> str:
        return "counting-v1"

    def predict_with_usage(self, text: str, d: date | None) -> Prediction:
        with self.lock:
            self.calls += 1
            n = self.calls
        if self.fail_every and n % self.fail_every == 0:
            raise RuntimeError("boom")
        tokens_in = self.tokens_in if self.tokens_in is not None else max(1, round(len(text) / 4))
        with self.lock:
            self.tokens_total += tokens_in
        return Prediction(lexicon_score(text), raw="x", tokens_in=tokens_in, tokens_out=4)

    def predict(self, text: str, date: date | None = None) -> float:
        return self.predict_with_usage(text, date).value


def make(df: pd.DataFrame, model: Any, **kw: Any) -> Audit:
    kw.setdefault("n_boot", 200)
    kw.setdefault("progress", False)
    return Audit(model, df, CUT, **kw)


def test_requests_are_deduplicated_across_probes(demo_df: pd.DataFrame) -> None:
    model = Counting()
    audit = make(demo_df, model, cache=None)
    n_unique_texts = len(set(zip(demo_df.text, demo_df.date, strict=True)))
    est_cd = audit.estimate([probes.CutoffDecay()])
    est_both = audit.estimate([probes.CutoffDecay(), probes.Mask()])
    assert est_cd.calls_total == n_unique_texts
    # Mask adds masked variants but shares the originals with CutoffDecay
    assert est_both.calls_total < est_cd.calls_total + audit.estimate([probes.Mask()]).calls_total
    audit.run([probes.CutoffDecay(), probes.Mask()])
    assert model.calls == est_both.calls_to_make


def test_rerun_hits_cache(demo_df: pd.DataFrame, tmp_path: Path) -> None:
    path = tmp_path / "c.sqlite"
    first = Counting()
    r1 = make(demo_df, first, cache=path).run([probes.CutoffDecay()])
    second = Counting()
    audit = make(demo_df, second, cache=path)
    assert audit.estimate([probes.CutoffDecay()]).calls_to_make == 0
    r2 = audit.run([probes.CutoffDecay()])
    assert second.calls == 0
    assert r2.run.calls_cached == r1.run.calls_made
    assert r1.findings[0].estimates == r2.findings[0].estimates


def test_repeats_make_distinct_calls(demo_df: pd.DataFrame) -> None:
    model = Counting()
    small = demo_df.head(300)
    r = make(small, model, n_repeats=3, cache=None).run([probes.CutoffDecay(min_n=10)])
    assert model.calls == 3 * len(set(zip(small.text, small.date, strict=True)))
    assert r.run.prediction_std_within_item == 0.0  # deterministic model
    assert cache_key("f", "t", None, 0) != cache_key("f", "t", None, 1)


def test_estimate_prices_tokens(demo_df: pd.DataFrame) -> None:
    pricing = Pricing(input_per_mtok=1.0, output_per_mtok=10.0)
    est = make(demo_df, Counting(), pricing=pricing, cache=None).estimate([probes.CutoffDecay()])
    assert est.priced
    expected = (est.tokens_in * 1.0 + est.tokens_out_max * 10.0) / 1e6
    assert est.usd == pytest.approx(expected, abs=1e-4)
    assert est.tokens_out_max == 4 * est.calls_to_make


def test_unpriced_estimate_says_so(demo_df: pd.DataFrame) -> None:
    est = make(demo_df, Counting(), cache=None).estimate()
    assert not est.priced
    assert "no pricing" in str(est)


def test_budget_refused_up_front(demo_df: pd.DataFrame) -> None:
    model = Counting()
    audit = make(demo_df, model, pricing=Pricing(input_per_mtok=100.0), cache=None)
    with pytest.raises(BudgetExceeded, match="exceeds the budget"):
        audit.run(budget_usd=0.01)
    assert model.calls == 0


def test_budget_never_exceeded_under_concurrency(
    demo_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = Counting()
    pricing = Pricing(input_per_mtok=100.0, output_per_mtok=100.0)
    audit = make(demo_df, model, pricing=pricing, cache=None, concurrency=16)
    est = audit.estimate([probes.CutoffDecay()])
    budget = est.usd / 3
    # skip the up-front refusal to exercise the in-flight guard
    monkeypatch.setattr(
        type(audit), "_estimate", lambda self, plan: est.model_copy(update={"usd": 0.0})
    )
    with pytest.raises(BudgetExceeded, match="re-run"):
        audit.run([probes.CutoffDecay()], budget_usd=budget)
    spent = pricing.cost(model.tokens_total, 4 * model.calls)
    assert model.calls > 0
    assert spent <= budget


def test_budget_guard_adapts_to_underestimated_tokens() -> None:
    from amnesia.cost import BudgetGuard

    g = BudgetGuard(budget_usd=1.0)
    r = g.try_reserve(0.01)
    assert r == 0.01
    g.settle(0.01, r, 0.05)  # the call cost 5x its estimate
    assert g.scale == pytest.approx(5.5)
    assert g.try_reserve(0.01) == pytest.approx(0.055)
    assert BudgetGuard(None).try_reserve(1e9) == 1e9


def test_bare_function_is_cached_in_memory_only(demo_df: pd.DataFrame) -> None:
    audit = make(demo_df, lambda text: lexicon_score(text), cache=".amnesia/x.sqlite")
    r = audit.run([probes.CutoffDecay()])
    assert any("in memory only" in w for w in r.run.warnings)
    assert not Path(".amnesia/x.sqlite").exists()


def test_persistent_cache_with_cache_id(demo_df: pd.DataFrame, tmp_path: Path) -> None:
    path = tmp_path / "c.sqlite"
    make(demo_df, lambda text: 1.0, cache=path, cache_id="sig-v1").run([probes.CutoffDecay()])
    assert len(SQLiteCache(path)) > 0


def test_some_failures_are_recorded(demo_df: pd.DataFrame) -> None:
    r = make(demo_df, Counting(fail_every=50), cache=None).run([probes.CutoffDecay()])
    assert r.run.calls_failed > 0
    assert any("failed" in w for w in r.run.warnings)


def test_mostly_failing_predictor_aborts(demo_df: pd.DataFrame) -> None:
    with pytest.raises(AuditError, match="boom"):
        make(demo_df, Counting(fail_every=1), cache=None).run([probes.CutoffDecay()])


def test_sqlite_cache_roundtrip(tmp_path: Path) -> None:
    c = SQLiteCache(tmp_path / "c.sqlite")
    c.put("k", Prediction(float("nan"), raw="??"))
    got = c.get("k")
    assert got is not None
    assert got.raw == "??"
    assert got.value != got.value  # NaN survives
    assert "k" in c
    assert c.get("missing") is None
    c.close()


def test_fakes_use_memory_cache_by_default(
    demo_df: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # a real cache may exist in the project folder
    make(demo_df.head(50), FakeHonestModel()).run([probes.CutoffDecay(min_n=5)])
    assert not Path(".amnesia/cache.sqlite").exists()


def test_run_audit_helper(demo_df: pd.DataFrame) -> None:
    from amnesia import run_audit

    r = run_audit(FakeHonestModel(), demo_df, CUT, n_boot=100, progress=False)
    assert {f.probe for f in r.findings} == {"CutoffDecay", "Mask"}
