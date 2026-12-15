from __future__ import annotations

import io
import json
import zipfile
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pandas as pd
import pytest

from amnesia.data import load_dataset
from amnesia.datasets import Company, GkgClient, build_gkg_dataset, load_universe
from amnesia.datasets.gkg import (
    noise_reason,
    parse_gkg,
    slot_times,
    strip_site_suffix,
    universe_key,
)

NVDA = Company("Nvidia", "NVDA", ("GeForce",))
GS = Company("Goldman Sachs", "GS")
C = Company("Citigroup", "C", ("Citi",), exclude=("Citi Field",))
INTC = Company("Intel", "INTC")
FORD = Company(
    "Ford", "F", ("Ford Motor", "Lincoln"), match_aliases=("Ford Motor",), exclude=("Doug Ford",)
)
APPLE = Company("Apple", "AAPL", ("iPhone",), match_aliases=())


def gkg_row(ts: str, title: str, url: str, domain: str = "news.example", coll: str = "1") -> str:
    extras = f"<PAGE_AUTHORS>X</PAGE_AUTHORS><PAGE_TITLE>{title}</PAGE_TITLE>"
    cols = [f"{ts}-1", ts, coll, domain, url] + [""] * 21 + [extras]
    return "\t".join(cols)


def gkg_zip(rows: list[str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("x.gkg.csv", "\n".join(rows) + "\n")
    return buf.getvalue()


def test_title_pattern_is_case_aware() -> None:
    pat = APPLE.title_pattern()
    assert pat.search("Apple beats estimates")
    assert pat.search("APPLE BEATS ESTIMATES")
    assert not pat.search("an apple a day")
    assert not pat.search("New iPhone launches")  # alias used for masking only
    assert pat.search("$AAPL rallies")


def test_match_aliases_and_exclusions() -> None:
    assert FORD.mentioned_in("Ford Motor recalls 100,000 trucks")
    assert FORD.mentioned_in("Ford cuts guidance")
    assert not FORD.mentioned_in("Lincoln memorial reopens")
    assert not FORD.mentioned_in("Doug Ford slams tariffs")
    assert FORD.mentioned_in("Doug Ford meets Ford executives")
    assert not C.mentioned_in("Mets win at Citi Field")
    assert C.mentioned_in("Citi beats estimates")


def test_load_universe_match_and_exclude(tmp_path: Path) -> None:
    p = tmp_path / "u.csv"
    p.write_text(
        "name,ticker,aliases,match,exclude,query\n"
        "Disney,DIS,ESPN;Hulu,,,\n"
        "Ford,F,Ford Motor,Ford Motor,Doug Ford;Harrison Ford,\n",
        encoding="utf-8",
    )
    dis, ford = load_universe(p)
    assert dis.aliases == ("ESPN", "Hulu")
    assert dis.match_aliases == ()  # the column exists, so an empty cell means name only
    assert not dis.mentioned_in("Lakers trade star, per ESPN")
    assert ford.exclude == ("Doug Ford", "Harrison Ford")
    assert universe_key([dis, ford]) != universe_key([dis])


def test_slot_times() -> None:
    t = slot_times(date(2025, 1, 30), date(2025, 2, 1), (18, 0))
    assert t[0] == datetime(2025, 1, 30, 0, tzinfo=UTC)
    assert t[-1] == datetime(2025, 1, 31, 18, tzinfo=UTC)
    assert len(t) == 4


@pytest.mark.parametrize(
    ("raw", "domain", "clean"),
    [
        ("Nvidia beats estimates - Reuters", "reuters.com", "Nvidia beats estimates"),
        ("Nvidia stock: buy now? | The Motley Fool", "fool.com", "Nvidia stock: buy now?"),
        ("Apple jumps - here's why", "fool.com", "Apple jumps - here's why"),
        ("Short - Reuters", "reuters.com", "Short - Reuters"),
    ],
)
def test_strip_site_suffix(raw: str, domain: str, clean: str) -> None:
    assert strip_site_suffix(raw, domain) == clean


@pytest.mark.parametrize(
    ("title", "company", "reason"),
    [
        ("Pacifica Partners Sells 225 Shares of Nvidia Co. (NASDAQ:NVDA)", NVDA, "holdings notice"),
        ("Acme LLC Has $5.2 Million Stock Position in Nvidia (NASDAQ:NVDA)", NVDA, "holdings"),
        ("Nvidia takes stake in Intel", INTC, None),
        ("Nvidia takes stake in Intel", NVDA, None),
        ("Cummins (NYSE:CMI) Price Target Lowered to $430.00 at Citigroup", C, "analyst"),
        ("Goldman Sachs upgrades Nvidia to buy", GS, "analyst"),
        ("Goldman Sachs upgrades Nvidia to buy", NVDA, None),
        ("Nvidia price target raised by Goldman Sachs analysts", GS, "analyst"),
        ("Goldman Sachs raises dividend", GS, None),
        ("Goldman Sachs downgraded at Citi", GS, None),
        ("Goldman Sachs downgraded at Citi", C, "analyst"),
        ("Best Nvidia deals: save $400 on a GeForce card", NVDA, "shopping"),
        ("GeForce RTX at 50% Off", NVDA, "shopping"),
        ("Black Friday online sales rise 11%, beating Nvidia forecast", NVDA, None),
        ("Nvidia's $5B deal with Intel closes", NVDA, None),
        ("How to watch the Nvidia keynote", NVDA, "viewing guide"),
        ("Nvidia up", NVDA, "too short"),
    ],
)
def test_noise_reason(title: str, company: Company, reason: str | None) -> None:
    got = noise_reason(title, company)
    if reason is None:
        assert got is None
    else:
        assert got is not None
        assert reason in got


def test_parse_gkg_skips_non_web_and_untitled() -> None:
    rows = [
        gkg_row("20250306120000", "Nvidia &amp; partners", "u1"),
        gkg_row("20250306120000", "Nvidia elsewhere", "u2", coll="2"),
        "\t".join(["x", "20250306120000", "1", "d", "u3"] + [""] * 22),
        "truncated\trow",
    ]
    parsed = list(parse_gkg("\n".join(rows).encode()))
    assert parsed == [("20250306120000", "news.example", "u1", "Nvidia & partners")]


def closes_frame() -> pd.DataFrame:
    idx = pd.to_datetime(["2025-03-06", "2025-03-07", "2025-03-10", "2025-03-11"])
    return pd.DataFrame(
        {
            "NVDA": [100.0, 110.0, 99.0, 99.0],
            "GS": [500.0, 505.0, 500.0, 510.0],
            "SPY": [500.0, 505.0, 500.0, 510.0],
        },
        index=idx,
    )


class FakeServer:
    """Serves GKG zips by timestamp; everything else is a 404."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files
        self.requested: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        ts = request.url.path.rsplit("/", 1)[-1].split(".")[0]
        self.requested.append(ts)
        if ts in self.files:
            return httpx.Response(200, content=self.files[ts])
        return httpx.Response(404)


def client_for(tmp_path: Path, server: FakeServer) -> GkgClient:
    return GkgClient(
        cache_dir=tmp_path / "gkg",
        client=httpx.Client(transport=httpx.MockTransport(server)),
        sleep=lambda s: None,
        now=lambda: datetime(2025, 6, 1, tzinfo=UTC),
    )


def test_gkg_build_follows_the_data_contract(tmp_path: Path) -> None:
    server = FakeServer(
        {
            # the 12:00 file is missing, so the builder reads 12:15 instead
            "20250306121500": gkg_zip(
                [
                    gkg_row("20250306121500", "Nvidia beats estimates - Reuters", "a", "reuters.c"),
                    gkg_row("20250306121500", "Nvidia beats estimates", "b"),  # repeat
                    gkg_row("20250306121500", "Goldman Sachs upgrades Nvidia to buy", "c"),
                    gkg_row("20250306121500", "Chip stocks rally on AI demand", "d"),
                    gkg_row(
                        "20250306121500",
                        "Acme LLC Sells 225 Shares of Nvidia Co. (NASDAQ:NVDA)",
                        "e",
                    ),
                ]
            ),
            "20250307000000": gkg_zip(
                [gkg_row("20250307000000", "Goldman Sachs raises dividend", "f")]
            ),
            "20250311180000": b"",  # empty file, and no fallback either
        }
    )
    client = client_for(tmp_path, server)
    df = build_gkg_dataset(
        [NVDA, GS],
        date(2025, 3, 6),
        date(2025, 3, 12),
        slots=(0, 12, 18),
        client=client,
        workers=2,
        closes=closes_frame(),
    )
    st = df.attrs["gkg"]
    assert st["slots"] == 18
    assert st["mentions"] == 6  # a, b, c×2 (Nvidia and Goldman), e, f
    assert st["dropped"] == {"holdings notice": 1, "company is the analyst": 1}
    assert st["duplicates"] == 1
    assert sorted(df["text"]) == [
        "Goldman Sachs raises dividend",
        "Goldman Sachs upgrades Nvidia to buy",
        "Nvidia beats estimates",
    ]
    assert set(df.loc[df.text.str.startswith("Goldman Sachs upgrades"), "ticker"]) == {"NVDA"}
    assert df.attrs["dropped_no_price"] == 0
    assert "GDELT" in df.attrs["source"]
    assert len(load_dataset(df, warn=False)) == 3

    # everything is cached: a second build makes no requests
    n = len(server.requested)
    again = build_gkg_dataset(
        [NVDA, GS],
        date(2025, 3, 6),
        date(2025, 3, 12),
        slots=(0, 12, 18),
        client=client,
        closes=closes_frame(),
    )
    assert len(server.requested) == n
    assert list(again["id"]) == list(df["id"])
    cached = json.loads(
        (client.cache_dir / universe_key([NVDA, GS]) / "20250306120000.json").read_text()
    )
    assert cached["file"] == "20250306121500"


def test_recent_missing_slots_are_not_cached(tmp_path: Path) -> None:
    client = client_for(tmp_path, FakeServer({}))
    client.now = lambda: datetime(2025, 3, 6, 20, tzinfo=UTC)
    key = universe_key([NVDA])
    old = client.slot(datetime(2025, 3, 1, tzinfo=UTC), [NVDA], key)
    new = client.slot(datetime(2025, 3, 6, 18, tzinfo=UTC), [NVDA], key)
    assert old["file"] is None
    assert new["file"] is None
    assert client.cache_path(datetime(2025, 3, 1, tzinfo=UTC), key).exists()
    assert not client.cache_path(datetime(2025, 3, 6, 18, tzinfo=UTC), key).exists()
    assert client.missing == 2


def test_server_errors_are_retried(tmp_path: Path) -> None:
    calls = {"n": 0}
    body = gkg_zip([gkg_row("20250306000000", "Nvidia beats estimates", "a")])

    def flaky(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(503) if calls["n"] < 3 else httpx.Response(200, content=body)

    client = GkgClient(
        cache_dir=tmp_path,
        client=httpx.Client(transport=httpx.MockTransport(flaky)),
        sleep=lambda s: None,
    )
    rec = client.slot(datetime(2025, 3, 6, tzinfo=UTC), [NVDA], "k")
    assert rec["file"] == "20250306000000"
    assert [m["title"] for m in rec["mentions"]] == ["Nvidia beats estimates"]
