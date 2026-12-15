"""The two-phase Probe interface.

1. `plan()` declares every (text, date) the probe needs scored. No model calls.
2. `analyze()` turns the returned predictions into a Finding.

Because planning is separate, the runner can give an exact cost estimate,
deduplicate calls shared by several probes, and enforce the budget up front.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import ClassVar

import numpy as np
import numpy.typing as npt

from amnesia.data import CutoffRange, Dataset
from amnesia.metrics import Metric
from amnesia.report import Finding

ORIGINAL = "original"


@dataclass(frozen=True)
class PredictionRequest:
    item_id: str
    variant: str  # "original", "mask:entities", …
    text: str
    date: date | None

    @property
    def call_key(self) -> tuple[str, str | None]:
        """Requests with the same text and date are one model call."""
        return (self.text, self.date.isoformat() if self.date else None)


@dataclass(frozen=True)
class ProbeContext:
    cutoff: CutoffRange | None
    metric: Metric
    n_boot: int = 2000
    seed: int = 0

    def rng(self, *labels: str) -> np.random.Generator:
        """Independent, reproducible stream per probe/purpose, whatever the probe order."""
        digest = hashlib.sha256("|".join((str(self.seed), *labels)).encode()).digest()
        return np.random.default_rng(int.from_bytes(digest[:8], "big"))


class Predictions:
    """Predictions by (item_id, variant), averaged over repeats."""

    def __init__(self, values: Mapping[tuple[str, str], float]) -> None:
        self._v = dict(values)

    def array(self, ds: Dataset, variant: str) -> npt.NDArray[np.float64]:
        return np.array([self._v.get((i, variant), np.nan) for i in ds.ids], dtype=np.float64)

    def __len__(self) -> int:
        return len(self._v)


class Probe(ABC):
    name: ClassVar[str]

    @abstractmethod
    def plan(self, ds: Dataset, ctx: ProbeContext) -> list[PredictionRequest]: ...

    @abstractmethod
    def analyze(self, ds: Dataset, preds: Predictions, ctx: ProbeContext) -> Finding: ...

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


def original_requests(ds: Dataset) -> list[PredictionRequest]:
    return [PredictionRequest(it.id, ORIGINAL, it.text, it.date) for it in ds]
