from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console

from amnesia.metrics import Estimate
from amnesia.report import AuditReport, Finding, RunInfo, Severity


def run_info() -> RunInfo:
    return RunInfo(
        amnesia_version="0.1.0",
        predictor="Fake",
        predictor_fingerprint="fp",
        dataset_fingerprint="abc",
        n_items=10,
        model_cutoff="2024-06-01",
        metric="ic",
        seed=0,
        n_boot=100,
        n_repeats=1,
    )


def finding(probe: str, sev: Severity, **kw: object) -> Finding:
    return Finding.model_validate(
        {"probe": probe, "headline": "h", "severity": sev, "interpretation": "i", **kw}
    )


def verdict(*sevs: tuple[str, Severity]) -> AuditReport:
    return AuditReport.build(run_info(), [finding(p, s) for p, s in sevs])


def test_verdicts() -> None:
    assert verdict(("CutoffDecay", Severity.HIGH), ("Mask", Severity.HIGH)).severity == "high"
    assert "agree" in verdict(("CutoffDecay", Severity.HIGH), ("Mask", Severity.MEDIUM)).verdict
    ok = verdict(("CutoffDecay", Severity.OK), ("Mask", Severity.OK))
    assert ok.severity == Severity.OK
    assert "not proof" in ok.verdict
    inc = verdict(("CutoffDecay", Severity.INCONCLUSIVE), ("Mask", Severity.OK))
    assert inc.severity == Severity.INCONCLUSIVE
    assert verdict().severity == Severity.INCONCLUSIVE


def test_decay_without_masking_signature_is_ambiguous() -> None:
    r = verdict(("CutoffDecay", Severity.HIGH), ("Mask", Severity.OK))
    assert r.severity == Severity.MEDIUM
    assert "alpha decay" in r.verdict


def test_renderers(tmp_path: Path) -> None:
    est = Estimate(value=0.1, ci_low=0.05, ci_high=0.15, n=100)
    rep = AuditReport.build(
        run_info(),
        [
            finding(
                "CutoffDecay",
                Severity.HIGH,
                estimates={"decay": est},
                warnings=["careful"],
                tables=[{"title": "T", "columns": ["a", "b"], "rows": [["1", "2"]]}],
            )
        ],
    )
    md = rep.to_markdown(tmp_path / "a.md")
    assert "## CutoffDecay" in md
    assert "+0.100 [+0.050, +0.150]" in md
    assert "| 1 | 2 |" in md
    assert (tmp_path / "a.md").read_text(encoding="utf-8") == md
    data = json.loads(rep.to_json(tmp_path / "a.json"))
    assert data["findings"][0]["estimates"]["decay"]["value"] == 0.1
    assert AuditReport.model_validate(data) == rep
    console = Console(record=True, width=100)
    console.print(rep)
    assert "CutoffDecay" in console.export_text()
