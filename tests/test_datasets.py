from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

from amnesia.data import load_dataset
from amnesia.datasets import (
    Company,
    GdeltClient,
    attach_returns,
    build_gdelt_dataset,
    clean_title,
    collect_headlines,
    load_universe,
    next_day_returns,
)
from amnesia.datasets.gdelt import GdeltError, month_windows

NVDA = Company("Nvidia", "NVDA", ("GeForce",))


def art(title: str, seen: str, url: str = "", domain: str = "news.example") -> dict[str, Any]:
    return {"title": title, "seendate": seen, "url": url or f"https://x/{title}", "domain": domain}


def client_for(tmp_path: Path, handler: Any) -> GdeltClient:
    return GdeltClient(
        cache_dir=tmp_path / "gdelt",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=lambda s: None,
    )


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("Nvidia , Inc . beats estimates", "Nvidia, Inc. beats estimates"),
        ("This is Nvidia ' s secret weapon", "This is Nvidia's secret weapon"),
        ("4 reasons to own Nvidia By Investing . com", "4 reasons to own Nvidia By Investing.com"),
        ("Shares up 3 . 5 % ( report )", "Shares up 3.5% (report)"),
        ("Arm - based laptops � First", "Arm - based laptops First"),
        ("Best of 2025. 5 stocks to buy", "Best of 2025. 5 stocks to buy"),
    ],
)
def test_clean_title(raw: str, clean: str) -> None:
    assert clean_title(raw) == clean


def test_title_pattern() -> None:
    pat = NVDA.title_pattern()
    assert pat.search("NVIDIA beats")
    assert pat.search("New GeForce cards")
    assert pat.search("$NVDA rallies")
    assert pat.search("Chipmaker (NASDAQ: NVDA) rallies")
    assert not pat.search("Envidia is a Spanish word")
    assert not pat.search("Chip stocks rally")


def test_month_windows() -> None:
    w = list(month_windows(date(2025, 11, 15), date(2026, 2, 10)))
    assert w[0] == (datetime(2025, 11, 15, tzinfo=UTC), datetime(2025, 12, 1, tzinfo=UTC))
    assert w[-1] == (datetime(2026, 2, 1, tzinfo=UTC), datetime(2026, 2, 10, tzinfo=UTC))
    assert len(w) == 4


def test_client_caches_and_backs_off(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []
    slept: list[float] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req)
        if len(calls) == 1:
            return httpx.Response(429, text="Please limit requests to one every 5 seconds")
        return httpx.Response(200, json={"articles": [art("Nvidia beats", "20250303T120000Z")]})

    c = GdeltClient(
        cache_dir=tmp_path / "g",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=slept.append,
    )
    lo, hi = datetime(2025, 3, 1, tzinfo=UTC), datetime(2025, 4, 1, tzinfo=UTC)
    a = c.articles('"Nvidia"', lo, hi)
    assert len(a) == 1
    assert c.rate_limited == 1
    assert 60.0 in slept
    params = dict(calls[-1].url.params)
    assert params["sort"] == "hybridrel"
    assert params["startdatetime"] == "20250301000000"
    assert c.is_cached('"Nvidia"', lo, hi)
    assert c.articles('"Nvidia"', lo, hi) == a  # from cache
    assert len(calls) == 2


def test_client_empty_and_bad_bodies(tmp_path: Path) -> None:
    lo, hi = datetime(2025, 3, 1, tzinfo=UTC), datetime(2025, 4, 1, tzinfo=UTC)
    empty = client_for(tmp_path / "a", lambda r: httpx.Response(200, text=""))
    assert empty.articles("q", lo, hi) == []
    bad = client_for(tmp_path / "b", lambda r: httpx.Response(200, text="Your query was bad"))
    with pytest.raises(GdeltError, match="did not return JSON"):
        bad.articles("q", lo, hi)


def test_collect_filters_dedupes_and_caps(tmp_path: Path) -> None:
    arts = [
        art("Nvidia beats estimates", "20250303T120000Z", "u1"),
        art("Nvidia beats estimates", "20250304T120000Z", "u2"),  # syndicated duplicate
        art("Chip stocks rally on AI demand", "20250305T120000Z", "u3"),  # not about Nvidia
        art("Short", "20250305T120000Z", "u4"),
        art("GeForce prices cut ahead of launch", "20250306T120000Z", "u5"),
        art("Nvidia from another month", "20250415T120000Z", "u6"),  # outside the window
    ] + [art(f"Nvidia story number {i}", "20250310T120000Z", f"v{i}") for i in range(20)]
    client = client_for(tmp_path, lambda r: httpx.Response(200, json={"articles": arts}))
    heads = collect_headlines([NVDA], date(2025, 3, 1), date(2025, 4, 1), 5, client)
    assert len(heads) == 5
    titles = {h.title for h in heads}
    assert "Chip stocks rally on AI demand" not in titles
    assert "Nvidia from another month" not in titles
    # the same seed picks the same sample
    again = collect_headlines([NVDA], date(2025, 3, 1), date(2025, 4, 1), 5, client)
    assert [h.id for h in again] == [h.id for h in heads]


def closes_frame() -> pd.DataFrame:
    idx = pd.to_datetime(["2025-03-06", "2025-03-07", "2025-03-10", "2025-03-11"])
    return pd.DataFrame(
        {"NVDA": [100.0, 110.0, 99.0, 99.0], "SPY": [500.0, 505.0, 500.0, 510.0]}, index=idx
    )


def test_next_day_returns_respect_the_close() -> None:
    closes = closes_frame()
    seen = [
        datetime(2025, 3, 6, 14, 0, tzinfo=UTC),  # 09:00 NY Thu → Thu close → Fri close
        datetime(2025, 3, 6, 22, 0, tzinfo=UTC),  # 17:00 NY Thu, after close → Fri → Mon
        datetime(2025, 3, 8, 15, 0, tzinfo=UTC),  # Saturday → Mon close → Tue close
        datetime(2025, 3, 11, 15, 0, tzinfo=UTC),  # last session: no next close
    ]
    raw, exc, event = next_day_returns(closes, ["NVDA"] * 4, seen)
    assert raw[0] == pytest.approx(0.10)
    assert exc[0] == pytest.approx(0.10 - 0.01)
    assert raw[1] == pytest.approx(99 / 110 - 1)
    assert event[1] == date(2025, 3, 7)
    assert raw[2] == pytest.approx(0.0)
    assert exc[2] == pytest.approx(-0.02)
    assert np.isnan(raw[3])
    assert event[3] is None


def test_unknown_ticker_gets_no_outcome() -> None:
    raw, _, _ = next_day_returns(closes_frame(), ["ZZZZ"], [datetime(2025, 3, 6, 14, tzinfo=UTC)])
    assert np.isnan(raw[0])


def test_build_dataset_follows_the_data_contract(tmp_path: Path) -> None:
    arts = [
        art("Nvidia beats estimates on March 6, 2025", "20250306T140000Z", "a"),
        art("Nvidia (NASDAQ: NVDA) cuts outlook", "20250307T140000Z", "b"),
        art("Nvidia story after the last close", "20250311T150000Z", "c"),
    ]
    client = client_for(tmp_path, lambda r: httpx.Response(200, json={"articles": arts}))
    df = build_gdelt_dataset(
        [NVDA], date(2025, 3, 1), date(2025, 4, 1), client=client, closes=closes_frame()
    )
    assert len(df) == 2
    assert df.attrs["dropped_no_price"] == 1
    assert "GDELT" in df.attrs["source"]
    ds = load_dataset(df, warn=False)
    assert ds.items[0].aliases == ("GeForce",)
    out = tmp_path / "h.csv"
    df.to_csv(out, index=False)
    assert len(load_dataset(out, warn=False)) == 2  # aliases survive the CSV roundtrip


def test_attach_returns_raw_mode() -> None:
    df = pd.DataFrame(
        {"ticker": ["NVDA"], "seen_utc": [datetime(2025, 3, 6, 14, tzinfo=UTC).isoformat()]}
    )
    out, dropped = attach_returns(df, closes_frame(), excess=False)
    assert dropped == 0
    assert out.outcome[0] == pytest.approx(0.10)


def test_load_universe(tmp_path: Path) -> None:
    p = tmp_path / "u.csv"
    p.write_text(
        'name,ticker,aliases,query\nAlphabet,GOOGL,Google;YouTube,("Alphabet" OR "Google")\n'
        "Nvidia,NVDA,,\n,,,\n",
        encoding="utf-8",
    )
    u = load_universe(p)
    assert [c.ticker for c in u] == ["GOOGL", "NVDA"]
    assert u[0].aliases == ("Google", "YouTube")
    assert u[0].gdelt_query() == '("Alphabet" OR "Google") sourcelang:english'
    assert u[1].gdelt_query() == '"Nvidia" sourcelang:english'


def test_example_universe_is_valid() -> None:
    u = load_universe(Path(__file__).parents[1] / "examples" / "gdelt" / "universe.csv")
    assert len(u) >= 50
    assert len({c.ticker for c in u}) == len(u)
    json.dumps([c.gdelt_query() for c in u])
