"""Probes planned for later versions. They exist so the API is visible; they don't run yet."""

from __future__ import annotations

from amnesia.data import Dataset
from amnesia.probes.base import PredictionRequest, Predictions, Probe, ProbeContext
from amnesia.report import Finding


class _Planned(Probe):
    version = "v0.2"

    def plan(self, ds: Dataset, ctx: ProbeContext) -> list[PredictionRequest]:
        raise NotImplementedError(f"{self.name} is planned for {self.version}; see PLAN.md")

    def analyze(self, ds: Dataset, preds: Predictions, ctx: ProbeContext) -> Finding:
        raise NotImplementedError(f"{self.name} is planned for {self.version}; see PLAN.md")
