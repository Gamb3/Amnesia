"""Data contract: the `Item` schema, validation and loading.

An audit runs on a list of `Item`s. Each one is a piece of text (a headline, a
paragraph, a transcript chunk) with the date it was published, the company it
is about, and the outcome that actually followed (e.g. next-day return).
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import warnings
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

REQUIRED_COLUMNS = ("id", "text", "date", "entity", "outcome")
OPTIONAL_COLUMNS = ("ticker", "aliases")


class DataValidationError(ValueError):
    """Raised when the input data breaks the data contract. Lists every problem found."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = list(problems)
        shown = "\n".join(f"  - {p}" for p in self.problems[:25])
        more = f"\n  ... and {len(self.problems) - 25} more" if len(self.problems) > 25 else ""
        super().__init__(f"{len(self.problems)} problem(s) in the input data:\n{shown}{more}")


class Item(BaseModel):
    """One scored unit of text."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    text: str
    date: date
    entity: str
    outcome: float
    ticker: str | None = None
    aliases: tuple[str, ...] = ()

    @field_validator("id", "text", "entity")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("must be a non-empty string")
        return v

    @field_validator("outcome")
    @classmethod
    def _finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("must be a finite number")
        return v

    @field_validator("date", mode="before")
    @classmethod
    def _parse_date(cls, v: Any) -> Any:
        if isinstance(v, datetime):
            return v.date()
        if isinstance(v, pd.Timestamp):
            return v.date()
        return v

    @field_validator("ticker", mode="before")
    @classmethod
    def _blank_ticker(cls, v: Any) -> Any:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return None
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @field_validator("aliases", mode="before")
    @classmethod
    def _parse_aliases(cls, v: Any) -> Any:
        return tuple(_parse_aliases(v))


def _parse_aliases(v: Any) -> list[str]:
    """Accept a list, a JSON or Python list literal, or a ';'-separated string."""
    if v is None:
        return []
    if isinstance(v, float) and math.isnan(v):
        return []
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return []
        if s.startswith("["):
            try:
                parsed = json.loads(s)
            except json.JSONDecodeError:
                # DataFrame.to_csv writes lists as Python reprs: ['a', 'b']
                parsed = ast.literal_eval(s)
            if not isinstance(parsed, list):
                raise ValueError("aliases JSON must be a list of strings")
            return [str(a).strip() for a in parsed if str(a).strip()]
        return [a.strip() for a in s.split(";") if a.strip()]
    if isinstance(v, Iterable):
        return [str(a).strip() for a in v if str(a).strip()]
    raise ValueError(f"cannot interpret aliases value {v!r}")


@dataclass(frozen=True)
class CutoffRange:
    """A model's training cutoff. Always a range: cutoffs are fuzzy."""

    start: date
    end: date

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError(f"cutoff range end {self.end} is before start {self.start}")

    @property
    def is_point(self) -> bool:
        return self.start == self.end

    @classmethod
    def parse(cls, value: CutoffLike) -> CutoffRange:
        if isinstance(value, CutoffRange):
            return value
        if isinstance(value, (tuple, list)):
            if len(value) != 2:
                raise ValueError("model_cutoff range must have exactly two dates (start, end)")
            return cls(_to_date(value[0]), _to_date(value[1]))
        d = _to_date(value)
        return cls(d, d)

    def __str__(self) -> str:
        return str(self.start) if self.is_point else f"{self.start} … {self.end}"


DateLike = date | datetime | str | pd.Timestamp
CutoffLike = DateLike | tuple[DateLike, DateLike] | list[DateLike] | CutoffRange


def _to_date(v: DateLike) -> date:
    if isinstance(v, datetime):  # includes pd.Timestamp
        return v.date()
    if isinstance(v, date):
        return v
    return date.fromisoformat(str(v).strip()[:10])


@dataclass(frozen=True)
class Split:
    pre: Dataset
    ambiguous: Dataset
    post: Dataset


@dataclass(frozen=True)
class Dataset:
    """An immutable, validated collection of items."""

    items: tuple[Item, ...]
    warnings: tuple[str, ...] = field(default=(), compare=False)

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self) -> Iterator[Item]:
        return iter(self.items)

    @cached_property
    def ids(self) -> list[str]:
        return [it.id for it in self.items]

    @cached_property
    def outcomes(self) -> npt.NDArray[np.float64]:
        return np.array([it.outcome for it in self.items], dtype=np.float64)

    @cached_property
    def dates(self) -> npt.NDArray[np.datetime64]:
        return np.array([it.date for it in self.items], dtype="datetime64[D]")

    @cached_property
    def fingerprint(self) -> str:
        """Stable hash of the content, recorded in reports for reproducibility."""
        h = hashlib.sha256()
        for it in self.items:
            h.update(it.model_dump_json().encode())
        return h.hexdigest()[:16]

    def subset(self, mask: Sequence[bool] | npt.NDArray[np.bool_]) -> Dataset:
        return Dataset(tuple(it for it, keep in zip(self.items, mask, strict=True) if keep))

    def split(self, cutoff: CutoffRange) -> Split:
        """pre: strictly before the range; post: strictly after; ambiguous: inside it."""
        pre = [it.date < cutoff.start for it in self.items]
        post = [it.date > cutoff.end for it in self.items]
        amb = [not (a or b) for a, b in zip(pre, post, strict=True)]
        return Split(self.subset(pre), self.subset(amb), self.subset(post))


DataSource = pd.DataFrame | Sequence[Item] | Dataset | str | Path


def load_dataset(src: DataSource, *, warn: bool = True) -> Dataset:
    """Load and validate data from a DataFrame, a list of Items, or a .csv / .jsonl path.

    Collects every validation error before raising, so users fix their file once.
    Soft problems (e.g. items that never name their entity) are kept on
    `Dataset.warnings` and, if `warn`, also emitted as Python warnings.
    """
    if isinstance(src, Dataset):
        return src
    if isinstance(src, (str, Path)):
        src = _read_path(Path(src))
    if isinstance(src, pd.DataFrame):
        items, problems = _items_from_frame(src)
    else:
        raw: list[object] = list(src)
        problems = [
            f"element {i} is {type(it).__name__}, expected Item"
            for i, it in enumerate(raw)
            if not isinstance(it, Item)
        ]
        items = [it for it in raw if isinstance(it, Item)]
    if not items and not problems:
        problems.append("dataset is empty")

    seen: dict[str, int] = {}
    for it in items:
        seen[it.id] = seen.get(it.id, 0) + 1
    dupes = [k for k, n in seen.items() if n > 1]
    if dupes:
        problems.append(f"duplicate ids ({len(dupes)}): {', '.join(dupes[:10])}")
    if problems:
        raise DataValidationError(problems)

    found = _soft_checks(items)
    if warn:
        for w in found:
            warnings.warn(w, stacklevel=2)
    return Dataset(tuple(items), tuple(found))


def _read_path(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, dtype={"id": str, "ticker": str})
    if suffix in (".jsonl", ".ndjson"):
        return pd.read_json(path, lines=True, dtype={"id": str, "ticker": str})
    raise ValueError(f"unsupported file type {suffix!r}: use .csv or .jsonl")


def _items_from_frame(df: pd.DataFrame) -> tuple[list[Item], list[str]]:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return [], [f"missing required column(s): {', '.join(missing)}"]
    cols = [c for c in (*REQUIRED_COLUMNS, *OPTIONAL_COLUMNS) if c in df.columns]
    items: list[Item] = []
    problems: list[str] = []
    for row_no, rec in enumerate(df[cols].to_dict(orient="records")):
        rec = {str(k): v for k, v in rec.items()}
        rec["id"] = str(rec["id"])
        if not isinstance(rec["date"], (date, datetime, pd.Timestamp)):
            try:
                rec["date"] = _to_date(rec["date"])
            except (ValueError, TypeError):
                problems.append(f"row {row_no} (id={rec['id']}): unparseable date {rec['date']!r}")
                continue
        try:
            items.append(Item.model_validate(rec))
        except ValidationError as e:
            for err in e.errors():
                loc = ".".join(str(p) for p in err["loc"])
                problems.append(f"row {row_no} (id={rec['id']}): {loc}: {err['msg']}")
    return items, problems


def _soft_checks(items: Sequence[Item]) -> list[str]:
    out: list[str] = []
    not_found = [
        it.id
        for it in items
        if it.entity.lower() not in it.text.lower()
        and not any(a.lower() in it.text.lower() for a in it.aliases)
        and not (it.ticker and it.ticker.lower() in it.text.lower())
    ]
    if not_found:
        share = len(not_found) / len(items)
        out.append(
            f"{len(not_found)} item(s) ({share:.0%}) never mention their entity, ticker or "
            "aliases; entity masking cannot change them."
        )
    texts: dict[str, int] = {}
    for it in items:
        texts[it.text] = texts.get(it.text, 0) + 1
    n_dup = sum(n for n in texts.values() if n > 1)
    if n_dup:
        out.append(f"{n_dup} item(s) share their exact text with another item.")
    return out
