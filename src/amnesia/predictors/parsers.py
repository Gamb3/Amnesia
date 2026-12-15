"""Turn a model's text output into a float. A failed parse gives NaN, never an exception."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL | re.IGNORECASE)
_FLOAT_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")

DEFAULT_LABELS: Mapping[str, float] = {
    "positive": 1.0,
    "bullish": 1.0,
    "negative": -1.0,
    "bearish": -1.0,
    "neutral": 0.0,
}


def strip_reasoning(text: str) -> str:
    """Drop <think>…</think> blocks some open models emit before the answer."""
    return _THINK_RE.sub("", text)


@dataclass(frozen=True)
class NumberParser:
    """First number in the output, optionally clipped to [lo, hi]."""

    lo: float | None = None
    hi: float | None = None
    name: str = "number"

    def __call__(self, text: str) -> float:
        m = _FLOAT_RE.search(strip_reasoning(text))
        if not m:
            return math.nan
        v = float(m.group())
        if self.lo is not None:
            v = max(self.lo, v)
        if self.hi is not None:
            v = min(self.hi, v)
        return v


@dataclass(frozen=True)
class LabelParser:
    """The earliest label word in the output, mapped to a number."""

    labels: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_LABELS))
    name: str = "label"

    def __call__(self, text: str) -> float:
        low = strip_reasoning(text).lower()
        best: tuple[int, float] | None = None
        for word, val in self.labels.items():
            m = re.search(rf"\b{re.escape(word.lower())}\b", low)
            if m and (best is None or m.start() < best[0]):
                best = (m.start(), val)
        return best[1] if best else math.nan


@dataclass(frozen=True)
class RegexParser:
    """First capture group (or whole match) of a regex, as a float."""

    pattern: str
    name: str = "regex"

    def __call__(self, text: str) -> float:
        m = re.search(self.pattern, strip_reasoning(text))
        if not m:
            return math.nan
        try:
            return float(m.group(1) if m.groups() else m.group())
        except ValueError:
            return math.nan


Parser = Callable[[str], float]


def get_parser(spec: str | Parser) -> Parser:
    """'number' | 'label' | 'regex:<pattern>' | any callable."""
    if not isinstance(spec, str):
        return spec
    if spec == "number":
        return NumberParser()
    if spec == "label":
        return LabelParser()
    if spec.startswith("regex:"):
        return RegexParser(spec.removeprefix("regex:"))
    raise ValueError(f"unknown parser {spec!r}; use 'number', 'label' or 'regex:<pattern>'")


def parser_id(p: Parser) -> str:
    """Identity of a parser for cache keys."""
    return repr(p) if hasattr(p, "name") else getattr(p, "__qualname__", repr(p))
