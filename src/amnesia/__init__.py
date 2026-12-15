"""amnesia — leakage audits for LLM financial backtests.

from amnesia import Audit, probes
audit = Audit(predict=my_signal, data=df, model_cutoff=("2024-06-01", "2024-12-31"))
print(audit.estimate())
report = audit.run([probes.CutoffDecay(), probes.Mask()], budget_usd=5.0)
report.to_markdown("audit.md")
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("llm-amnesia")
except PackageNotFoundError:  # pragma: no cover - running from a source tree without install
    __version__ = "0.0.0"

from amnesia import probes
from amnesia.audit import Audit, AuditError, run_audit
from amnesia.cost import BudgetExceeded, CostEstimate, Pricing
from amnesia.data import CutoffRange, Dataset, DataValidationError, Item, load_dataset
from amnesia.metrics import Estimate, HitRate, SpearmanIC
from amnesia.report import AuditReport, Finding, Severity

__all__ = [
    "Audit",
    "AuditError",
    "AuditReport",
    "BudgetExceeded",
    "CostEstimate",
    "CutoffRange",
    "DataValidationError",
    "Dataset",
    "Estimate",
    "Finding",
    "HitRate",
    "Item",
    "Pricing",
    "Severity",
    "SpearmanIC",
    "__version__",
    "load_dataset",
    "probes",
    "run_audit",
]
