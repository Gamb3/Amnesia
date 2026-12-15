from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from amnesia.data import CutoffRange, DataValidationError, Item, load_dataset


def test_load_from_dataframe(small_df: pd.DataFrame) -> None:
    ds = load_dataset(small_df)
    assert len(ds) == 3
    assert ds.items[0].aliases == ("Wile Coyote", "RoadRunner 3000")
    assert ds.items[1].aliases == ()
    assert ds.items[2].aliases == ("Hank Scorpio",)
    assert ds.items[0].date == date(2024, 3, 4)
    assert ds.outcomes.tolist() == [0.01, -0.02, 0.005]


def test_load_from_csv_and_jsonl(small_df: pd.DataFrame, tmp_path: Path) -> None:
    csv = tmp_path / "d.csv"
    small_df.to_csv(csv, index=False)
    assert load_dataset(csv).fingerprint == load_dataset(small_df).fingerprint
    jl = tmp_path / "d.jsonl"
    small_df.assign(aliases=[["Wile Coyote", "RoadRunner 3000"], [], ["Hank Scorpio"]]).to_json(
        jl, orient="records", lines=True
    )
    assert load_dataset(jl).fingerprint == load_dataset(small_df).fingerprint


def test_aliases_survive_a_csv_roundtrip(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "id": ["a"],
            "text": ["Acme up"],
            "date": ["2024-01-01"],
            "entity": ["Acme"],
            "aliases": [["O'Neil", "Road Runner"]],
            "outcome": [0.1],
        }
    )
    df.to_csv(tmp_path / "d.csv", index=False)  # writes the list as a Python repr
    assert load_dataset(tmp_path / "d.csv").items[0].aliases == ("O'Neil", "Road Runner")


def test_load_from_items() -> None:
    it = Item(id="x", text="E rises", date=date(2024, 1, 1), entity="E", outcome=0.1)
    assert len(load_dataset([it])) == 1


def test_all_problems_reported_together(small_df: pd.DataFrame) -> None:
    bad = small_df.copy()
    bad.loc[0, "date"] = "not a date"
    bad.loc[1, "outcome"] = float("nan")
    bad.loc[2, "id"] = "b"
    with pytest.raises(DataValidationError) as exc:
        load_dataset(bad)
    msg = str(exc.value)
    assert "unparseable date" in msg
    assert "finite" in msg


def test_duplicate_ids() -> None:
    df = pd.DataFrame(
        {
            "id": ["a", "a"],
            "text": ["x", "y"],
            "date": ["2024-01-01"] * 2,
            "entity": ["E"] * 2,
            "outcome": [0.0, 1.0],
        }
    )
    with pytest.raises(DataValidationError, match="duplicate ids"):
        load_dataset(df)


def test_missing_columns() -> None:
    with pytest.raises(DataValidationError, match="missing required column"):
        load_dataset(pd.DataFrame({"id": ["a"], "text": ["x"]}))


def test_soft_warning_when_entity_absent() -> None:
    df = pd.DataFrame(
        {
            "id": ["a"],
            "text": ["shares rose"],
            "date": ["2024-01-01"],
            "entity": ["Acme"],
            "outcome": [0.0],
        }
    )
    with pytest.warns(UserWarning, match="never mention their entity"):
        ds = load_dataset(df)
    assert ds.warnings


def test_cutoff_range_and_split(small_df: pd.DataFrame) -> None:
    ds = load_dataset(small_df)
    cr = CutoffRange.parse(("2024-06-01", "2024-12-31"))
    sp = ds.split(cr)
    assert [it.id for it in sp.pre] == ["a"]
    assert [it.id for it in sp.ambiguous] == ["b"]
    assert [it.id for it in sp.post] == ["c"]
    assert CutoffRange.parse("2024-06-01").is_point
    with pytest.raises(ValueError, match="before start"):
        CutoffRange.parse(("2024-06-01", "2024-01-01"))
