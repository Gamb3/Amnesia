"""Builders for real audit datasets. v0.2: company headlines from GDELT + next-day returns.

from amnesia.datasets import build_gdelt_dataset, load_universe
df = build_gdelt_dataset(load_universe("universe.csv"), date(2025, 1, 1), date.today())
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path

import pandas as pd

from amnesia.datasets.gdelt import (
    GDELT_CITATION,
    Company,
    GdeltClient,
    Headline,
    clean_title,
    collect_headlines,
    load_universe,
)
from amnesia.datasets.prices import MARKET, fetch_closes, next_day_returns


def headlines_frame(headlines: Sequence[Headline]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [h.id for h in headlines],
            "text": [h.title for h in headlines],
            "date": [h.date_ny for h in headlines],
            "entity": [h.company.name for h in headlines],
            "ticker": [h.company.ticker for h in headlines],
            "aliases": [list(h.company.aliases) for h in headlines],
            "seen_utc": [h.seen_utc.isoformat() for h in headlines],
            "domain": [h.domain for h in headlines],
            "url": [h.url for h in headlines],
        }
    )


def attach_returns(
    df: pd.DataFrame, closes: pd.DataFrame, excess: bool = True
) -> tuple[pd.DataFrame, int]:
    """Add `outcome` (next-day return, market-adjusted if `excess`) and drop rows without one.
    Returns the frame and the number of rows dropped."""
    seen = pd.to_datetime(df["seen_utc"], utc=True).dt.to_pydatetime()
    raw, exc, event = next_day_returns(closes, list(df["ticker"]), list(seen))
    out = df.assign(
        ret_next_day=raw,
        ret_next_day_excess=exc,
        event_session=pd.Series(event, dtype=object, index=df.index),
        outcome=exc if excess else raw,
    )
    keep = out["outcome"].notna()
    return out[keep].reset_index(drop=True), int((~keep).sum())


def build_gdelt_dataset(
    companies: Sequence[Company],
    start: date,
    end: date,
    per_window: int = 8,
    client: GdeltClient | None = None,
    closes: pd.DataFrame | None = None,
    excess: bool = True,
    price_cache: str | Path = ".amnesia/prices",
    on_progress: Callable[[int, int, str], None] | None = None,
) -> pd.DataFrame:
    """Headlines (GDELT) + outcomes (yfinance), following the amnesia data contract."""
    heads = collect_headlines(companies, start, end, per_window, client, on_progress=on_progress)
    df = headlines_frame(heads)
    if closes is None:
        closes = fetch_closes([c.ticker for c in companies] + [MARKET], start, end, price_cache)
    df, dropped = attach_returns(df, closes, excess)
    df.attrs["dropped_no_price"] = dropped
    df.attrs["source"] = GDELT_CITATION
    return df


__all__ = [
    "GDELT_CITATION",
    "Company",
    "GdeltClient",
    "Headline",
    "attach_returns",
    "build_gdelt_dataset",
    "clean_title",
    "collect_headlines",
    "fetch_closes",
    "headlines_frame",
    "load_universe",
    "next_day_returns",
]
