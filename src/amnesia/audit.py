"""The audit runner: plan → dedupe → cache → estimate → budget → execute → analyze → report."""

from __future__ import annotations

import math
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn

from amnesia import __version__
from amnesia.cache import DEFAULT_CACHE_PATH, Cache, MemoryCache, SQLiteCache, cache_key
from amnesia.cost import (
    INPUT_TOKEN_MARGIN,
    BudgetExceeded,
    BudgetGuard,
    CostEstimate,
    Pricing,
    token_counter,
)
from amnesia.data import CutoffLike, CutoffRange, Dataset, DataSource, load_dataset
from amnesia.metrics import Metric, get_metric
from amnesia.predictors.base import BoundPredictor, Prediction, bind
from amnesia.probes import Predictions, Probe, ProbeContext, default_probes
from amnesia.probes.base import PredictionRequest
from amnesia.report import AuditReport, RunInfo

CallKey = tuple[str, str | None]  # (text, iso date or None)
_UNSET: Literal["default"] = "default"


class AuditError(RuntimeError):
    pass


@dataclass
class _Call:
    key: CallKey
    repeat: int
    cache_key: str
    worst_usd: float


@dataclass
class _Plan:
    requests: dict[str, list[PredictionRequest]]
    calls: list[_Call]
    cached: dict[tuple[CallKey, int], Prediction] = field(default_factory=dict)


class RateLimiter:
    """Token bucket: at most `rate` calls per second across threads."""

    def __init__(self, rate: float | None) -> None:
        self.rate = rate
        self._lock = threading.Lock()
        self._next = time.monotonic()

    def acquire(self) -> None:
        if not self.rate:
            return
        with self._lock:
            now = time.monotonic()
            wait_s = max(0.0, self._next - now)
            self._next = max(now, self._next) + 1.0 / self.rate
        if wait_s:
            time.sleep(wait_s)


class Audit:
    """Run leakage probes against a prediction function.

    >>> audit = Audit(predict=my_signal, data=df, model_cutoff=("2024-06-01", "2024-12-31"))
    >>> print(audit.estimate())
    >>> report = audit.run(budget_usd=5.0)
    """

    def __init__(
        self,
        predict: object,
        data: DataSource,
        model_cutoff: CutoffLike | None = None,
        *,
        metric: str | Metric = "ic",
        cache: str | Path | Cache | Literal["default"] | None = _UNSET,
        cache_id: str | None = None,
        pricing: Pricing | None = None,
        n_repeats: int = 1,
        concurrency: int = 8,
        rate_limit_per_s: float | None = None,
        n_boot: int = 2000,
        seed: int = 0,
        title: str | None = None,
        progress: bool = True,
    ) -> None:
        if n_repeats < 1:
            raise ValueError("n_repeats must be ≥ 1")
        self.predictor: BoundPredictor = bind(predict, cache_id=cache_id)
        self.dataset: Dataset = load_dataset(data, warn=False)
        self.cutoff = CutoffRange.parse(model_cutoff) if model_cutoff is not None else None
        self.metric = get_metric(metric)
        self.pricing = pricing
        self.n_repeats = n_repeats
        self.concurrency = max(1, concurrency)
        self.rate_limiter = RateLimiter(rate_limit_per_s)
        self.n_boot = n_boot
        self.seed = seed
        self.title = title
        self.progress = progress
        self._notes: list[str] = []
        self.cache = self._open_cache(cache)

    # ------------------------------------------------------------------ public API
    @property
    def context(self) -> ProbeContext:
        return ProbeContext(self.cutoff, self.metric, self.n_boot, self.seed)

    def estimate(self, probes: Sequence[Probe] | None = None) -> CostEstimate:
        """Exact call count and a worst-case cost, before spending anything."""
        plan = self._plan(list(probes) if probes is not None else default_probes())
        return self._estimate(plan)

    def run(
        self, probes: Sequence[Probe] | None = None, budget_usd: float | None = None
    ) -> AuditReport:
        probes = list(probes) if probes is not None else default_probes()
        plan = self._plan(probes)
        est = self._estimate(plan)
        if budget_usd is not None and self.pricing is None and not self.predictor.is_free:
            self._notes.append(
                "A budget was set but no pricing was given, so spend could not be tracked."
            )
        if budget_usd is not None and est.priced and est.usd > budget_usd:
            raise BudgetExceeded(
                f"Worst-case cost ${est.usd:,.2f} exceeds the budget ${budget_usd:,.2f}. "
                "Raise the budget, use fewer probes or items, or lower max_tokens.\n" + str(est)
            )
        guard = BudgetGuard(budget_usd if est.priced else None)
        results, stats = self._execute(plan, guard)
        preds = self._collect(plan, results)

        ctx = self.context
        findings = [p.analyze(self.dataset, preds, ctx) for p in probes]
        run = RunInfo(
            amnesia_version=__version__,
            title=self.title,
            predictor=self.predictor.name,
            predictor_fingerprint=self.predictor.fingerprint,
            dataset_fingerprint=self.dataset.fingerprint,
            n_items=len(self.dataset),
            model_cutoff=str(self.cutoff) if self.cutoff else None,
            metric=self.metric.name,
            seed=self.seed,
            n_boot=self.n_boot,
            n_repeats=self.n_repeats,
            calls_made=stats["made"],
            calls_cached=stats["cached"],
            calls_failed=stats["failed"],
            usd_spent=round(guard.spent, 6),
            prediction_std_within_item=self._within_std(plan, results),
            warnings=[*self.dataset.warnings, *self._notes, *self.predictor.warnings()],
        )
        return AuditReport.build(run, findings)

    def close(self) -> None:
        self.cache.close()

    def __enter__(self) -> Audit:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ internals
    def _open_cache(self, cache: str | Path | Cache | Literal["default"] | None) -> Cache:
        if self.predictor.fingerprint is None:
            if cache not in (_UNSET, None):
                self._notes.append(
                    "Predictions were cached in memory only: a bare function has no stable "
                    "identity. Pass cache_id='my-signal-v1' to cache to disk across runs."
                )
            return MemoryCache()
        if cache is None:
            return MemoryCache()
        if cache == _UNSET:
            if self.predictor.source.__class__.__module__.startswith("amnesia.predictors.fakes"):
                return MemoryCache()  # fakes are instant; don't litter the disk
            return SQLiteCache(DEFAULT_CACHE_PATH)
        if isinstance(cache, (str, Path)):
            return SQLiteCache(cache)
        return cache

    def _plan(self, probes: list[Probe]) -> _Plan:
        if not probes:
            raise ValueError("no probes to run")
        ctx = self.context
        requests = {p.name: p.plan(self.dataset, ctx) for p in probes}
        unique: dict[CallKey, None] = {}
        for reqs in requests.values():
            for r in reqs:
                unique.setdefault(r.call_key, None)
        counter_name, count = token_counter()
        fp = self.predictor.fingerprint or "memory"
        calls: list[_Call] = []
        cached: dict[tuple[CallKey, int], Prediction] = {}
        for key in unique:
            d = date.fromisoformat(key[1]) if key[1] else None
            worst = 0.0
            if self.pricing is not None and not self.predictor.is_free:
                t_in = count(self.predictor.render(key[0], d))
                worst = self.pricing.cost(t_in * INPUT_TOKEN_MARGIN, self.predictor.max_tokens)
            for rep in range(self.n_repeats):
                ck = cache_key(fp, key[0], d, rep)
                hit = self.cache.get(ck)
                if hit is not None:
                    cached[(key, rep)] = hit
                else:
                    calls.append(_Call(key, rep, ck, worst))
        self._tokenizer = counter_name
        return _Plan(requests, calls, cached)

    def _estimate(self, plan: _Plan) -> CostEstimate:
        _, count = token_counter()
        tokens_in = 0
        for c in plan.calls:
            d = date.fromisoformat(c.key[1]) if c.key[1] else None
            tokens_in += count(self.predictor.render(c.key[0], d))
        tokens_out = self.predictor.max_tokens * len(plan.calls)
        priced = self.pricing is not None or self.predictor.is_free
        usd = (
            0.0
            if self.predictor.is_free
            else (self.pricing.cost(tokens_in, tokens_out) if self.pricing else 0.0)
        )
        notes = []
        if not priced:
            notes.append("no pricing given: pass pricing=Pricing(...) or set it in the config")
        if self.predictor.is_free:
            notes.append(f"{self.predictor.name} runs locally: $0")
        return CostEstimate(
            calls_total=len(plan.calls) + len(plan.cached),
            calls_cached=len(plan.cached),
            calls_to_make=len(plan.calls),
            tokens_in=tokens_in,
            tokens_out_max=tokens_out,
            usd=round(usd, 4),
            priced=priced,
            tokenizer=self._tokenizer,
            notes=notes,
        )

    def _execute(
        self, plan: _Plan, guard: BudgetGuard
    ) -> tuple[dict[tuple[CallKey, int], Prediction], dict[str, int]]:
        results: dict[tuple[CallKey, int], Prediction] = dict(plan.cached)
        stats = {"made": 0, "cached": len(plan.cached), "failed": 0}
        if not plan.calls:
            return results, stats
        errors: list[str] = []
        pred = self.predictor
        pricing = self.pricing

        def work(c: _Call) -> Prediction:
            self.rate_limiter.acquire()
            d = date.fromisoformat(c.key[1]) if c.key[1] else None
            return pred.call(c.key[0], d)

        progress = Progress(
            TextColumn("[bold]scoring"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            disable=not self.progress,
            transient=True,
        )
        budget_hit = False
        # with a budget, keep at most `concurrency` calls in flight to bound any overshoot
        max_pending = self.concurrency if guard.budget is not None else self.concurrency * 2
        with progress, ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            task = progress.add_task("scoring", total=len(plan.calls))
            pending: dict[Future[Prediction], tuple[_Call, float]] = {}
            todo = iter(plan.calls)
            exhausted = False
            while pending or not exhausted:
                while not exhausted and not budget_hit and len(pending) < max_pending:
                    c = next(todo, None)
                    if c is None:
                        exhausted = True
                        break
                    reserved = guard.try_reserve(c.worst_usd)
                    if reserved is None:
                        budget_hit = True
                        break
                    pending[pool.submit(work, c)] = (c, reserved)
                if budget_hit:
                    exhausted = True
                if not pending:
                    break
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for fut in done:
                    c, reserved = pending.pop(fut)
                    progress.advance(task)
                    try:
                        p = fut.result()
                    except Exception as e:  # a failed call is recorded, not fatal
                        guard.settle(c.worst_usd, reserved, 0.0)
                        stats["failed"] += 1
                        errors.append(f"{type(e).__name__}: {e}")
                        if stats["failed"] >= 10 and stats["failed"] > stats["made"]:
                            for f in pending:
                                f.cancel()
                            raise AuditError(
                                f"{stats['failed']} of the first calls failed; stopping. "
                                f"First error: {errors[0]}"
                            ) from e
                        continue
                    actual = c.worst_usd
                    if pricing is not None and p.tokens_in is not None and not pred.is_free:
                        actual = pricing.cost(p.tokens_in, p.tokens_out or 0)
                    guard.settle(c.worst_usd, reserved, actual)
                    stats["made"] += 1
                    self.cache.put(c.cache_key, p)
                    results[(c.key, c.repeat)] = p
        if budget_hit:
            raise BudgetExceeded(
                f"Budget ${guard.budget:,.2f} reached after {stats['made']:,} calls "
                f"(${guard.spent:,.2f} spent). Completed calls are cached: re-run with a higher "
                "budget to resume where this stopped."
            )
        if errors:
            self._notes.append(f"{len(errors)} call(s) failed and were skipped; first: {errors[0]}")
        return results, stats

    def _collect(self, plan: _Plan, results: dict[tuple[CallKey, int], Prediction]) -> Predictions:
        by_key: dict[CallKey, float] = {}
        for key in {r.call_key for reqs in plan.requests.values() for r in reqs}:
            vals = [results[(key, k)].value for k in range(self.n_repeats) if (key, k) in results]
            finite = [v for v in vals if math.isfinite(v)]
            by_key[key] = float(np.mean(finite)) if finite else math.nan
        values: dict[tuple[str, str], float] = {}
        for reqs in plan.requests.values():
            for r in reqs:
                values[(r.item_id, r.variant)] = by_key.get(r.call_key, math.nan)
        return Predictions(values)

    def _within_std(
        self, plan: _Plan, results: dict[tuple[CallKey, int], Prediction]
    ) -> float | None:
        if self.n_repeats < 2:
            return None
        groups: dict[CallKey, list[float]] = defaultdict(list)
        for (key, _), p in results.items():
            if math.isfinite(p.value):
                groups[key].append(p.value)
        stds = [float(np.std(v, ddof=1)) for v in groups.values() if len(v) > 1]
        return float(np.mean(stds)) if stds else None


def run_audit(
    predict: object | Callable[..., float],
    data: DataSource,
    model_cutoff: CutoffLike | None = None,
    probes: Sequence[Probe] | None = None,
    **kwargs: object,
) -> AuditReport:
    """One-call convenience wrapper around `Audit(...).run(...)`."""
    budget = kwargs.pop("budget_usd", None)
    with Audit(predict, data, model_cutoff, **kwargs) as audit:  # type: ignore[arg-type]
        return audit.run(probes, budget_usd=budget)  # type: ignore[arg-type]
