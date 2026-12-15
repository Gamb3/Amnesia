from __future__ import annotations

from datetime import date

import pytest

from amnesia.data import Item
from amnesia.masking import Masker, coverage, mask_all


def item(text: str, **kw: object) -> Item:
    base: dict[str, object] = {
        "id": "x",
        "text": text,
        "date": date(2024, 3, 4),
        "entity": "Apple Inc.",
        "ticker": "AAPL",
        "aliases": ("iPhone", "Tim Cook", "Cupertino"),
        "outcome": 0.0,
    }
    base.update(kw)
    return Item.model_validate(base)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Apple Inc. beats estimates", "Company X beats estimates"),
        ("Apple's iPhone sales jump", "Company X's Company X sales jump"),  # suffix stripped
        ("Apple (NASDAQ: AAPL) rises", "Company X rises"),
        ("$AAPL surges as Tim Cook speaks", "Company X surges as Company X speaks"),
        ("AAPL slips", "Company X slips"),
        ("Cupertino-based firm", "Company X-based firm"),
        ("pineapple prices", "pineapple prices"),  # word boundaries
        ("aapl lowercase is not a ticker", "aapl lowercase is not a ticker"),
    ],
)
def test_entities(text: str, expected: str) -> None:
    assert Masker().mask(item(text), "entities").text == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("reported on 2024-03-04", "reported on [DATE]"),
        ("on March 4, 2024 the firm", "on [DATE] the firm"),
        ("on 4 March 2024", "on [DATE]"),
        ("results for Q3 2024", "results for [DATE]"),
        ("3Q24 results", "[DATE] results"),
        ("for fiscal 2025 and FY24", "for [DATE] and [DATE]"),
        ("in 2023 sales", "in [DATE] sales"),
        ("third quarter of 2023", "[DATE]"),
        ("on Tuesday", "on [DATE]"),
        ("Marmora Labs", "Marmora Labs"),  # month prefix inside a word
    ],
)
def test_dates(text: str, expected: str) -> None:
    out = Masker().mask(item(text, entity="Nobody", ticker=None, aliases=()), "dates").text
    assert out == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("revenue up 12%", "revenue up [NUM]"),
        ("a $4.2 billion deal", "a [NUM] deal"),
        ("1,250 units", "[NUM] units"),
        ("margin of 3.5 percent", "margin of [NUM]"),
        ("A320 jets", "A320 jets"),  # alphanumeric product codes stay
        ("in 2024 sales rose 5%", "in [DATE] sales rose [NUM]"),  # years go to dates first
    ],
)
def test_numbers(text: str, expected: str) -> None:
    out = Masker().mask(item(text, entity="Nobody", ticker=None, aliases=()), "numbers").text
    assert out == expected


def test_levels_are_cumulative_and_counted() -> None:
    it = item("Apple beats Q3 2024 estimates by 5%")
    r = Masker().mask(it, "numbers")
    assert r.text == "Company X beats [DATE] estimates by [NUM]"
    assert r.counts == {"entities": 1, "dates": 1, "numbers": 1}
    assert Masker().mask(it, "entities").counts == {"entities": 1}


@pytest.mark.parametrize(
    ("text", "entity", "ticker", "expected"),
    [
        ("AT&T raises dividend", "AT&T", "T", "Company X raises dividend"),
        ("Citi leads Series C round", "Citigroup", "C", "Citi leads Series C round"),
        ("$C jumps", "Citigroup", "C", "Company X jumps"),
        ("Bank (NYSE: C) jumps", "Citigroup", "C", "Bank jumps"),
    ],
)
def test_short_tickers(text: str, entity: str, ticker: str, expected: str) -> None:
    it = item(text, entity=entity, ticker=ticker, aliases=())
    assert Masker().mask(it, "entities").text == expected


def test_custom_placeholders_and_global_terms() -> None:
    m = Masker(entity_placeholder="the firm", global_terms=("Samsung",))
    assert m.mask(item("Apple beats Samsung"), "entities").text == "the firm beats the firm"


def test_coverage() -> None:
    items = [item("Apple up"), item("shares up", id="y")]
    res = mask_all(items, "entities")
    assert coverage(res, "entities").share == 0.5


def test_unknown_level() -> None:
    with pytest.raises(ValueError, match="unknown mask level"):
        Masker().mask(item("x"), "people")  # type: ignore[arg-type]
