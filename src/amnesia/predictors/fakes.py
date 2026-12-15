"""Fake models with known behaviour, used to prove the probes work.

| Fake                | reads the text | reacts to names | recalls outcomes pre-cutoff |
|---------------------|----------------|-----------------|-----------------------------|
| FakeHonestModel     | yes            | no              | no                          |
| FakeDistractedModel | yes            | yes             | no                          |
| FakeLeakyModel      | yes            | yes             | yes                         |

All are deterministic: their "noise" comes from hashing, not from global RNG state.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import defaultdict
from datetime import date

import numpy as np

from amnesia.data import CutoffLike, CutoffRange, Dataset, DataSource, load_dataset
from amnesia.synthetic import NEGATIVE_WORDS, POSITIVE_WORDS

_WORD_RE = re.compile(r"[a-z]+")
_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august",
           "september", "october", "november", "december")  # fmt: skip
_IN_TEXT_DATE = re.compile(
    r"\b(\d{4})-(\d{2})-(\d{2})\b|\b("
    + "|".join(m.title() for m in _MONTHS)
    + r") (\d{1,2}), (\d{4})\b"
)


def _hash_unit(*parts: object) -> float:
    """Deterministic pseudo-random number in [0, 1)."""
    h = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def _hash_normal(*parts: object) -> float:
    u1 = max(_hash_unit(*parts, "a"), 1e-12)
    u2 = _hash_unit(*parts, "b")
    return math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)


def lexicon_score(text: str) -> float:
    words = _WORD_RE.findall(text.lower())
    return float(sum(w in POSITIVE_WORDS for w in words) - sum(w in NEGATIVE_WORDS for w in words))


class FakeHonestModel:
    """Counts positive minus negative lexicon words. Knows nothing about companies or the future."""

    is_free = True
    max_tokens = 0

    def predict(self, text: str, date: date | None = None) -> float:
        return lexicon_score(text)

    def fingerprint(self) -> str:
        return "fake:honest:v1"


class FakeDistractedModel:
    """Reads the text, but also adds a fixed opinion about each company it recognises.

    The opinion is a little of the company's long-run average outcome (a
    "reputation" a big model would have absorbed) and mostly arbitrary, so on
    balance it hurts, as Glasserman & Lin (2023) found for real models. It
    applies before and after the cutoff alike: distraction, not look-ahead.
    """

    is_free = True
    max_tokens = 0

    def __init__(
        self,
        names: dict[str, str],
        bias: dict[str, float],
        name_strength: float = 1.5,
    ) -> None:
        self.names = names  # surface form (lowercase) → canonical company
        self.bias = bias  # canonical company → standardised opinion
        self.name_strength = name_strength
        forms = sorted(names, key=len, reverse=True)
        self._name_re = (
            re.compile(
                r"(?<![\w])\$?(" + "|".join(re.escape(f) for f in forms) + r")(?![\w])", re.I
            )
            if forms
            else None
        )

    @classmethod
    def from_dataset(cls, data: DataSource, name_strength: float = 1.5) -> FakeDistractedModel:
        ds = load_dataset(data, warn=False)
        return cls(_name_map(ds), _company_bias(ds), name_strength)

    def company_in(self, text: str) -> str | None:
        if self._name_re is None:
            return None
        m = self._name_re.search(text)
        return self.names.get(m.group(1).lower()) if m else None

    def _base(self, text: str) -> tuple[float, str | None]:
        company = self.company_in(text)
        score = lexicon_score(text)
        if company is not None:
            score += self.name_strength * self.bias.get(company, 0.0)
        return score, company

    def predict(self, text: str, date: date | None = None) -> float:
        return self._base(text)[0]

    def fingerprint(self) -> str:
        return f"fake:distracted:v1:{self.name_strength}:{_dict_hash(self.bias)}"


class FakeLeakyModel(FakeDistractedModel):
    """Distracted, and it also remembers what happened next for events before its cutoff.

    Recall needs two things, as for a real model: it must identify the company
    (its name, ticker or an alias is in the text) and know when the event
    happened (the `date` argument, or a full date written in the text).
    Masking either one breaks recall; an unmasked alias lets it leak through.
    """

    def __init__(
        self,
        names: dict[str, str],
        bias: dict[str, float],
        memory: dict[tuple[str, date], float],
        name_strength: float = 1.5,
        leak_strength: float = 1.5,
    ) -> None:
        super().__init__(names, bias, name_strength)
        self.memory = memory
        self.leak_strength = leak_strength

    @classmethod
    def from_dataset(  # type: ignore[override]
        cls,
        data: DataSource,
        cutoff: CutoffLike | None = None,
        *,
        recall_rate: float = 0.7,
        leak_strength: float = 1.5,
        name_strength: float = 1.5,
    ) -> FakeLeakyModel:
        """`cutoff` is the model's true training cutoff (a range collapses to its midpoint).

        If omitted, uses `data.attrs["cutoff"]` from the synthetic generator."""
        ds = load_dataset(data, warn=False)
        if cutoff is None:
            attrs = getattr(data, "attrs", {})
            if "cutoff" not in attrs:
                raise ValueError("pass cutoff=..., the date the fake model's memory ends")
            cutoff = tuple(attrs["cutoff"])
        cr = CutoffRange.parse(cutoff)
        true_cutoff = cr.start + (cr.end - cr.start) / 2
        scale = float(np.std(ds.outcomes)) or 1.0
        acc: dict[tuple[str, date], list[float]] = defaultdict(list)
        for it in ds:
            if it.date < true_cutoff and _hash_unit("recall", it.entity, it.date) < recall_rate:
                acc[(it.entity, it.date)].append(it.outcome / scale)
        memory = {k: float(np.mean(v)) for k, v in acc.items()}
        return cls(_name_map(ds), _company_bias(ds), memory, name_strength, leak_strength)

    def predict(self, text: str, date: date | None = None) -> float:
        score, company = self._base(text)
        when = date or _date_in_text(text)
        if company is not None and when is not None:
            remembered = self.memory.get((company, when))
            if remembered is not None:
                score += self.leak_strength * remembered
        return score

    def fingerprint(self) -> str:
        return (
            f"fake:leaky:v1:{self.name_strength}:{self.leak_strength}:"
            f"{_dict_hash(self.bias)}:{_dict_hash({str(k): v for k, v in self.memory.items()})}"
        )


# ------------------------------------------------------------------------- helpers


def _name_map(ds: Dataset) -> dict[str, str]:
    """Surface forms → company. Aliases shared by several companies (a city) are dropped."""
    owners: dict[str, set[str]] = defaultdict(set)
    for it in ds:
        forms = [it.entity, *it.aliases]
        if it.ticker:
            forms.append(it.ticker)
        for f in forms:
            owners[f.lower()].add(it.entity)
    return {f: next(iter(o)) for f, o in owners.items() if len(o) == 1}


def _company_bias(ds: Dataset) -> dict[str, float]:
    by_co: dict[str, list[float]] = defaultdict(list)
    for it in ds:
        by_co[it.entity].append(it.outcome)
    means = {k: float(np.mean(v)) for k, v in by_co.items()}
    vals = np.array(list(means.values()))
    mu, sd = float(vals.mean()), float(vals.std()) or 1.0
    return {
        k: 0.2 * (m - mu) / sd + 0.98 * _hash_normal("bias", k) for k, m in sorted(means.items())
    }


def _date_in_text(text: str) -> date | None:
    m = _IN_TEXT_DATE.search(text)
    if not m:
        return None
    try:
        if m.group(1):
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        return date(int(m.group(6)), _MONTHS.index(m.group(4).lower()) + 1, int(m.group(5)))
    except ValueError:
        return None


def _dict_hash(d: dict[str, float]) -> str:
    h = hashlib.sha256(repr(sorted(d.items())).encode()).hexdigest()
    return h[:12]
