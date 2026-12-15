from __future__ import annotations

from amnesia.data import load_dataset
from amnesia.synthetic import make_demo_dataset


def test_reproducible_and_valid() -> None:
    a = make_demo_dataset(n_items=300, seed=11)
    b = make_demo_dataset(n_items=300, seed=11)
    c = make_demo_dataset(n_items=300, seed=12)
    assert a.equals(b)
    assert not a.equals(c)
    ds = load_dataset(a)
    assert len(ds) == 300
    assert a.attrs["cutoff"] == ("2024-06-01", "2024-12-31")


def test_every_masking_level_has_material() -> None:
    df = make_demo_dataset(n_items=500, seed=0)
    assert df.text.str.contains(r"\d{4}").mean() > 0.3  # dates / years
    assert df.text.str.contains(r"%|\$\d").mean() > 0.2  # numbers
    assert df.text.str.contains("maker").any()  # alias-only mentions


def test_aliases_can_be_withheld() -> None:
    df = make_demo_dataset(n_items=50, include_aliases=False)
    assert all(len(a) == 0 for a in df.aliases)
