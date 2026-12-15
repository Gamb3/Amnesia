"""Leakage probes. v0.1 ships CutoffDecay and Mask; the rest are planned."""

from amnesia.probes.base import PredictionRequest, Predictions, Probe, ProbeContext
from amnesia.probes.cutoff_decay import CutoffDecay
from amnesia.probes.mask import Mask
from amnesia.probes.propensity import Propensity
from amnesia.probes.recall import Recall
from amnesia.probes.transplant import Transplant

DEFAULT_PROBES = (CutoffDecay, Mask)

REGISTRY: dict[str, type[Probe]] = {
    "cutoff_decay": CutoffDecay,
    "mask": Mask,
    "recall": Recall,
    "propensity": Propensity,
    "transplant": Transplant,
}


def default_probes() -> list[Probe]:
    return [p() for p in DEFAULT_PROBES]


__all__ = [
    "DEFAULT_PROBES",
    "REGISTRY",
    "CutoffDecay",
    "Mask",
    "PredictionRequest",
    "Predictions",
    "Probe",
    "ProbeContext",
    "Propensity",
    "Recall",
    "Transplant",
    "default_probes",
]
