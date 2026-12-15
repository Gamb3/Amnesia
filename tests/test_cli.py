from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from amnesia.cli import app
from amnesia.synthetic import make_demo_dataset

runner = CliRunner()


def test_demo_runs_offline(tmp_path: Path) -> None:
    out = tmp_path / "demo.md"
    res = runner.invoke(
        app, ["demo", "--n", "1500", "--n-boot", "200", "--model", "leaky", "--markdown", str(out)]
    )
    assert res.exit_code == 0, res.output
    assert "HIGH" in res.output
    assert "Verdict" in out.read_text(encoding="utf-8")


def test_version() -> None:
    res = runner.invoke(app, ["version"])
    assert res.exit_code == 0


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    make_demo_dataset(n_items=800, seed=1).to_csv(tmp_path / "data.csv", index=False)
    (tmp_path / "my_signal.py").write_text(
        textwrap.dedent(
            """
            from amnesia.predictors.fakes import lexicon_score

            def score(text):
                return lexicon_score(text)
            """
        )
    )
    (tmp_path / "prompt.txt").write_text("Score -1..1: {text}")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def write_config(path: Path, predictor: dict[str, object]) -> Path:
    cfg = path / "audit.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "title": "test audit",
                "data": "data.csv",
                "model_cutoff": ["2024-06-01", "2024-12-31"],
                "predictor": predictor,
                "pricing": {"input_per_mtok": 0.5, "output_per_mtok": 1.5},
                "probes": ["cutoff_decay", "mask"],
                "run": {"n_boot": 200, "cache": ".amnesia/cache.sqlite"},
                "output": {"markdown": "out/audit.md", "json": "out/audit.json"},
            }
        )
    )
    (path / "out").mkdir(exist_ok=True)
    return cfg


def test_estimate_and_run_python_predictor(project: Path) -> None:
    cfg = write_config(
        project, {"kind": "python", "callable": "my_signal:score", "cache_id": "lex-v1"}
    )
    est = runner.invoke(app, ["estimate", str(cfg)])
    assert est.exit_code == 0, est.output
    assert "to make" in est.output
    res = runner.invoke(app, ["run", str(cfg), "--yes"])
    assert res.exit_code == 0, res.output
    report = json.loads((project / "out" / "audit.json").read_text(encoding="utf-8"))
    assert {f["probe"] for f in report["findings"]} == {"CutoffDecay", "Mask"}
    assert (project / ".amnesia" / "cache.sqlite").exists()


def test_estimate_openai_config_makes_no_calls(project: Path) -> None:
    cfg = write_config(
        project,
        {
            "kind": "openai_compatible",
            "base_url": "https://llm.example/v1",
            "model": "some-model",
            "prompt_file": "prompt.txt",
            "max_tokens": 8,
        },
    )
    res = runner.invoke(app, ["estimate", str(cfg)])
    assert res.exit_code == 0, res.output
    assert "$" in res.output


def test_run_declined_without_yes(project: Path) -> None:
    cfg = write_config(
        project,
        {
            "kind": "openai_compatible",
            "base_url": "https://llm.example/v1",
            "model": "some-model",
            "prompt": "{text}",
        },
    )
    res = runner.invoke(app, ["run", str(cfg)], input="n\n")
    assert res.exit_code == 1


def test_bad_config(project: Path) -> None:
    cfg = project / "bad.yaml"
    cfg.write_text("data: data.csv\npredictor: {kind: ollama}\n")
    res = runner.invoke(app, ["estimate", str(cfg)])
    assert res.exit_code != 0
