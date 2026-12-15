"""Quickstart: audit a model on synthetic data, fully offline.

    uv run python examples/quickstart.py

Swap FakeLeakyModel for your own predictor (any `text -> float` function, or
amnesia.predictors.Ollama / OpenAICompatible) and the synthetic frame for your data.
"""

from amnesia import Audit, probes
from amnesia.predictors import FakeLeakyModel
from amnesia.synthetic import make_demo_dataset

df = make_demo_dataset(n_items=3000, seed=0)  # id, text, date, entity, ticker, aliases, outcome
model = FakeLeakyModel.from_dataset(df)  # secretly remembers outcomes before mid-2024

audit = Audit(model, df, model_cutoff=("2024-06-01", "2024-12-31"))
print(audit.estimate())
report = audit.run([probes.CutoffDecay(), probes.Mask()])

print(report.verdict)
for finding in report.findings:
    print(f"{finding.probe:12} {finding.severity.badge:10} {finding.headline}")
report.to_markdown("audit.md")
report.to_json("audit.json")
