"""The Predictor protocol and the wrapper the runner uses around any predictor."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Predictor(Protocol):
    """Anything with `predict(text, date=None) -> float`. Higher means more bullish."""

    def predict(self, text: str, date: date | None = None) -> float: ...


@dataclass(frozen=True)
class Prediction:
    """One model call's result. Token counts are None when the backend doesn't report them."""

    value: float
    raw: str | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None


def stable_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


@dataclass
class BoundPredictor:
    """What the runner needs to know about a predictor, whatever the user passed in."""

    call: Callable[[str, date | None], Prediction]
    fingerprint: str | None  # None → only an in-memory cache is safe
    name: str
    is_free: bool
    max_tokens: int
    render: Callable[[str, date | None], str]
    source: object

    def warnings(self) -> list[str]:
        get = getattr(self.source, "get_warnings", None)
        return list(get()) if callable(get) else []


def bind(obj: object, cache_id: str | None = None) -> BoundPredictor:
    """Wrap an adapter, a fake, an object with `.predict`, or a bare callable.

    Persistent caching needs a fingerprint. Adapters and fakes provide one; for
    your own function pass `cache_id` (and change it whenever the function
    changes), otherwise predictions are cached in memory for this run only.
    """
    predict_fn: Callable[..., Any]
    if hasattr(obj, "predict") and callable(obj.predict):
        predict_fn = obj.predict
        name = type(obj).__name__
    elif callable(obj):
        predict_fn = obj
        name = getattr(obj, "__qualname__", type(obj).__name__)
    else:
        raise TypeError(f"{obj!r} is neither a Predictor nor a callable")

    takes_date = _accepts_date(predict_fn)
    with_usage = getattr(obj, "predict_with_usage", None)

    def call(text: str, d: date | None) -> Prediction:
        if callable(with_usage):
            res = with_usage(text, d)
            if not isinstance(res, Prediction):
                raise TypeError("predict_with_usage must return a Prediction")
            return res
        out = predict_fn(text, d) if takes_date else predict_fn(text)
        return Prediction(value=_to_float(out))

    fp_method = getattr(obj, "fingerprint", None)
    if cache_id is not None:
        fingerprint: str | None = f"user:{cache_id}"
    elif callable(fp_method):
        fingerprint = str(fp_method())
    else:
        fingerprint = None

    render_m = getattr(obj, "render_prompt", None)

    def render(text: str, d: date | None) -> str:
        return str(render_m(text, d)) if callable(render_m) else text

    return BoundPredictor(
        call=call,
        fingerprint=fingerprint,
        name=name,
        is_free=bool(getattr(obj, "is_free", False)),
        max_tokens=int(getattr(obj, "max_tokens", 16)),
        render=render,
        source=obj,
    )


def _accepts_date(fn: Callable[..., Any]) -> bool:
    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return True
    positional = [
        p
        for p in params
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.VAR_POSITIONAL)
    ]
    return len(positional) >= 2 or any(p.kind == p.VAR_POSITIONAL for p in params)


def _to_float(v: object) -> float:
    if v is None:
        return math.nan
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(str(v))
    except ValueError:
        return math.nan
