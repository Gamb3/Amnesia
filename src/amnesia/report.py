"""Findings, severities, the overall verdict, and renderers (markdown, JSON, rich)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from rich.console import Console, ConsoleOptions, Group, RenderResult
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from amnesia.metrics import Estimate


class Severity(StrEnum):
    OK = "ok"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    INCONCLUSIVE = "inconclusive"  # "we couldn't tell" is never shown as a pass

    @property
    def rank(self) -> int:
        return {"ok": 0, "inconclusive": 1, "low": 1, "medium": 2, "high": 3}[self.value]

    @property
    def badge(self) -> str:
        return {
            "ok": "✓ OK",
            "low": "· LOW",
            "medium": "▲ MEDIUM",
            "high": "⚠ HIGH",
            "inconclusive": "? INCONCLUSIVE",
        }[self.value]

    @property
    def style(self) -> str:
        return {
            "ok": "green",
            "low": "cyan",
            "medium": "yellow",
            "high": "bold red",
            "inconclusive": "magenta",
        }[self.value]


class TableData(BaseModel):
    title: str
    columns: list[str]
    rows: list[list[str]]


class Finding(BaseModel):
    probe: str
    headline: str
    severity: Severity
    interpretation: str
    estimates: dict[str, Estimate] = Field(default_factory=dict)
    stats: dict[str, float | int | str] = Field(default_factory=dict)
    tables: list[TableData] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class RunInfo(BaseModel):
    amnesia_version: str
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    title: str | None = None
    predictor: str
    predictor_fingerprint: str | None
    dataset_fingerprint: str
    n_items: int
    model_cutoff: str | None
    metric: str
    seed: int
    n_boot: int
    n_repeats: int
    calls_made: int = 0
    calls_cached: int = 0
    calls_failed: int = 0
    usd_spent: float = 0.0
    prediction_std_within_item: float | None = None
    warnings: list[str] = Field(default_factory=list)


class AuditReport(BaseModel):
    run: RunInfo
    findings: list[Finding]
    severity: Severity
    verdict: str

    @classmethod
    def build(cls, run: RunInfo, findings: list[Finding]) -> AuditReport:
        sev, verdict = _verdict(findings)
        return cls(run=run, findings=findings, severity=sev, verdict=verdict)

    def finding(self, probe: str) -> Finding:
        for f in self.findings:
            if f.probe == probe:
                return f
        raise KeyError(probe)

    # ----------------------------------------------------------------- renderers
    def to_json(self, path: str | Path | None = None) -> str:
        out = self.model_dump_json(indent=2)
        if path is not None:
            Path(path).write_text(out + "\n", encoding="utf-8")
        return out

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = json.loads(self.model_dump_json())
        return data

    def to_markdown(self, path: str | Path | None = None) -> str:
        r = self.run
        fp = (r.predictor_fingerprint or "none")[:24]
        title = r.title or "amnesia audit"
        lines = [
            f"# {title}",
            "",
            f"**Verdict — {self.severity.badge}:** {self.verdict}",
            "",
            "| Probe | Result | Severity |",
            "|---|---|---|",
        ]
        lines += [f"| {f.probe} | {f.headline} | {f.severity.badge} |" for f in self.findings]
        for f in self.findings:
            lines += ["", f"## {f.probe} — {f.severity.badge}", "", f.interpretation, ""]
            if f.estimates:
                lines += ["| Estimate | Value [95% CI] | n |", "|---|---|---|"]
                lines += [f"| {k} | {e.fmt()} | {e.n:,} |" for k, e in f.estimates.items()]
                lines.append("")
            for t in f.tables:
                lines += [f"**{t.title}**", "", "| " + " | ".join(t.columns) + " |"]
                lines.append("|" + "---|" * len(t.columns))
                lines += ["| " + " | ".join(row) + " |" for row in t.rows]
                lines.append("")
            if f.warnings:
                lines += [f"> ⚠ {w}" for w in f.warnings]
                lines.append("")
        lines += [
            "## Run",
            "",
            f"- predictor: `{r.predictor}` (fingerprint `{fp}`)",
            f"- data: {r.n_items:,} items (sha `{r.dataset_fingerprint}`)",
            f"- model cutoff: {r.model_cutoff or 'not given'}",
            f"- metric: {r.metric} · bootstrap: {r.n_boot:,} resamples · seed {r.seed}",
            f"- calls: {r.calls_made:,} made · {r.calls_cached:,} from cache · "
            f"{r.calls_failed:,} failed · ${r.usd_spent:,.2f} spent",
        ]
        if r.prediction_std_within_item is not None:
            lines.append(
                f"- nondeterminism: mean within-item std over {r.n_repeats} repeats = "
                f"{r.prediction_std_within_item:.4g}"
            )
        lines += [f"- ⚠ {w}" for w in r.warnings]
        lines += ["", f"<sub>amnesia {r.amnesia_version} · {r.created_at}</sub>", ""]
        out = "\n".join(lines)
        if path is not None:
            Path(path).write_text(out, encoding="utf-8")
        return out

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        r = self.run
        summary = Table.grid(padding=(0, 2))
        summary.add_column(style="bold")
        summary.add_column()
        summary.add_column(justify="right")
        for f in self.findings:
            summary.add_row(f.probe, f.headline, Text(f.severity.badge, style=f.severity.style))
        verdict = Text.assemble(("Verdict: ", "bold"), (self.verdict, self.severity.style))
        title = f"amnesia — {r.title or r.predictor} (n={r.n_items:,})"
        parts: list[Any] = [summary, Text(""), verdict]
        details: list[Any] = []
        for f in self.findings:
            details.append(Text(f"\n{f.probe}", style="bold underline"))
            details.append(Text(f.interpretation))
            for w in f.warnings:
                details.append(Text(f"⚠ {w}", style="yellow"))
        for w in r.warnings:
            details.append(Text(f"⚠ {w}", style="yellow"))
        yield Panel(
            Group(*parts), title=title, title_align="left", border_style=self.severity.style
        )
        yield Group(*details)
        yield Text(
            f"calls: {r.calls_made:,} made · {r.calls_cached:,} cached · "
            f"{r.calls_failed:,} failed · ${r.usd_spent:,.2f}",
            style="dim",
        )


def _verdict(findings: list[Finding]) -> tuple[Severity, str]:
    if not findings:
        return Severity.INCONCLUSIVE, "No probes were run."
    sevs = [f.severity for f in findings]
    worst = max(sevs, key=lambda s: (s.rank, s != Severity.INCONCLUSIVE))
    inconclusive = [f.probe for f in findings if f.severity == Severity.INCONCLUSIVE]
    by = {f.probe: f for f in findings}
    decay, mask = by.get("CutoffDecay"), by.get("Mask")
    flagged = (Severity.MEDIUM, Severity.HIGH)

    # Decay without a masking signature is ambiguous: alpha decay, a regime change,
    # or leakage through cues the masking missed. Say so instead of crying wolf.
    if decay and mask and decay.severity in flagged and mask.severity == Severity.OK:
        cov = mask.stats.get("coverage_entities")
        cov_txt = f" (entity masking reached {cov:.0%} of items)" if isinstance(cov, float) else ""
        others_high = any(
            f.severity == Severity.HIGH for f in findings if f.probe not in ("CutoffDecay", "Mask")
        )
        if not others_high:
            return Severity.MEDIUM, (
                "Performance drops after the cutoff, but masking finds no look-ahead. This may "
                "be ordinary alpha decay or a regime change, or the model may recognise events "
                f"through cues the masking missed{cov_txt}. Don't rely on pre-cutoff results "
                "until a point-in-time model or more post-cutoff data settles it."
            )

    if Severity.HIGH in sevs:
        agree = (
            decay is not None
            and mask is not None
            and decay.severity in flagged
            and mask.severity in flagged
        )
        return Severity.HIGH, (
            ("CutoffDecay and Mask agree: " if agree else "")
            + "the in-sample edge is overstated because the model appears to remember the "
            "future. Trust post-cutoff results only."
        )
    if Severity.MEDIUM in sevs:
        return Severity.MEDIUM, (
            "Some evidence of leakage. Treat pre-cutoff performance with caution and "
            "compare it against the post-cutoff numbers."
        )
    if inconclusive:
        return Severity.INCONCLUSIVE, (
            f"Could not reach a conclusion ({', '.join(inconclusive)}): see the probe details "
            "for what is missing — usually more post-cutoff data."
        )
    if Severity.LOW in sevs:
        return Severity.LOW, (
            "No material leakage detected at this sample size; minor effects noted below."
        )
    return worst, "No leakage detected at this sample size (which is not proof of no leakage)."
