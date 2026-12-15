"""Command-line interface: `amnesia demo`, `amnesia estimate`, `amnesia run`."""

from __future__ import annotations

import sys
import time
import warnings
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from amnesia import __version__

app = typer.Typer(
    help="amnesia — pytest for LLM backtests. Measures how much of an LLM signal's edge is "
    "the model remembering the future.",
    no_args_is_help=True,
    add_completion=False,
)


def _console() -> Console:
    # Windows consoles default to a legacy code page that can't print → ⚠ Δ
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure) and (stream.encoding or "").lower() not in ("utf-8", "utf8"):
            reconfigure(encoding="utf-8", errors="replace")
    return Console()


class DemoModel(StrEnum):
    leaky = "leaky"
    honest = "honest"
    distracted = "distracted"
    both = "both"
    all = "all"


@app.command()
def demo(
    n: Annotated[int, typer.Option(help="Number of synthetic headlines.")] = 4000,
    seed: Annotated[int, typer.Option(help="Seed for data generation and bootstrap.")] = 0,
    model: Annotated[
        DemoModel, typer.Option(help="Which fake model(s) to audit.")
    ] = DemoModel.both,
    n_boot: Annotated[int, typer.Option(help="Bootstrap resamples.")] = 1000,
    markdown: Annotated[
        Path | None, typer.Option(help="Also write the last report as markdown here.")
    ] = None,
) -> None:
    """Audit fake models on synthetic data. Offline, no API keys, a few seconds."""
    from amnesia import Audit
    from amnesia.predictors import FakeDistractedModel, FakeHonestModel, FakeLeakyModel
    from amnesia.synthetic import make_demo_dataset

    console = _console()
    t0 = time.perf_counter()
    df = make_demo_dataset(n_items=n, seed=seed)
    cutoff = df.attrs["cutoff"]
    builders: dict[str, Callable[[], object]] = {
        "leaky": lambda: FakeLeakyModel.from_dataset(df),
        "honest": lambda: FakeHonestModel(),
        "distracted": lambda: FakeDistractedModel.from_dataset(df),
    }
    names = {
        DemoModel.both: ["leaky", "honest"],
        DemoModel.all: ["leaky", "distracted", "honest"],
    }.get(model, [model.value])

    console.print(
        f"[dim]Synthetic data: {n:,} headlines about invented companies; model cutoff "
        f"{cutoff[0]} … {cutoff[1]}. The fake models are described in amnesia.predictors.fakes.[/]"
    )
    report = None
    for name in names:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            audit = Audit(
                builders[name](),
                df,
                cutoff,
                n_boot=n_boot,
                seed=seed,
                title=f"fake {name} model · sentiment → next-day return",
            )
        report = audit.run()
        console.print()
        console.print(report)
    if markdown is not None and report is not None:
        report.to_markdown(markdown)
        console.print(f"[dim]wrote {markdown}[/]")
    console.print(f"[dim]done in {time.perf_counter() - t0:.1f}s[/]")


@app.command()
def estimate(
    config: Annotated[Path, typer.Argument(help="Audit config (YAML).", exists=True)],
) -> None:
    """Count the calls and the worst-case cost of an audit, without making any calls."""
    console = _console()
    audit, cfg = _audit_from_config(config, console)
    with audit:
        est = audit.estimate(cfg.build_probes())
    console.print(str(est))


@app.command()
def run(
    config: Annotated[Path, typer.Argument(help="Audit config (YAML).", exists=True)],
    budget: Annotated[
        float | None, typer.Option(help="Hard spending cap in USD (needs pricing in config).")
    ] = None,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Don't ask before spending.")] = False,
) -> None:
    """Run the audit described in a config file and write the reports."""
    from amnesia.cost import BudgetExceeded

    console = _console()
    audit, cfg = _audit_from_config(config, console)
    with audit:
        probes = cfg.build_probes()
        est = audit.estimate(probes)
        console.print(str(est))
        if est.calls_to_make and not yes:
            unpriced = not est.priced
            if (est.usd > 0 or unpriced) and not typer.confirm(
                "Make these calls?" + (" (cost unknown: no pricing given)" if unpriced else ""),
                default=False,
            ):
                raise typer.Exit(1)
        try:
            report = audit.run(probes, budget_usd=budget)
        except BudgetExceeded as e:
            console.print(f"[bold red]Budget stop:[/] {e}")
            raise typer.Exit(2) from e
    console.print(report)
    if cfg.output.markdown:
        report.to_markdown(cfg.resolve(cfg.output.markdown))
        console.print(f"[dim]wrote {cfg.resolve(cfg.output.markdown)}[/]")
    if cfg.output.json_path:
        report.to_json(cfg.resolve(cfg.output.json_path))
        console.print(f"[dim]wrote {cfg.resolve(cfg.output.json_path)}[/]")


@app.command()
def version() -> None:
    """Print the installed version."""
    typer.echo(__version__)


def _audit_from_config(path: Path, console: Console):  # type: ignore[no-untyped-def]
    from amnesia import Audit
    from amnesia.config import load_config

    cfg = load_config(path)
    for p in (str(Path.cwd()), str(path.parent.resolve())):
        if p not in sys.path:
            sys.path.insert(0, p)  # so `callable: mymodule:fn` resolves next to the config
    predictor = cfg.build_predictor()
    audit = Audit(
        predictor,
        cfg.resolve(cfg.data),
        cfg.cutoff(),
        metric=cfg.metric,
        cache=str(cfg.resolve(cfg.run.cache)) if cfg.run.cache else None,
        cache_id=cfg.predictor.cache_id,
        pricing=cfg.pricing,
        n_repeats=cfg.run.n_repeats,
        concurrency=cfg.run.concurrency,
        rate_limit_per_s=cfg.run.rate_limit_per_s,
        n_boot=cfg.run.n_boot,
        seed=cfg.run.seed,
        title=cfg.title,
    )
    return audit, cfg


if __name__ == "__main__":  # pragma: no cover
    app()
