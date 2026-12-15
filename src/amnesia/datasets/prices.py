"""Daily closes and next-day returns. Prices are downloaded at runtime (yfinance, the
`[data]` extra) and cached under .amnesia/; they are never committed."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from amnesia.datasets.gdelt import NEW_YORK

MARKET = "SPY"
_CLOSE = time(16, 0)


def fetch_closes(
    tickers: Sequence[str],
    start: date,
    end: date,
    cache_dir: str | Path = ".amnesia/prices",
) -> pd.DataFrame:
    """Split- and dividend-adjusted daily closes (index: trading dates, columns: tickers)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    wanted = sorted(set(tickers))
    key = hashlib.sha256(f"{wanted}|{start}|{end}".encode()).hexdigest()[:16]
    path = cache_dir / f"closes_{key}.csv"
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)
    try:
        import yfinance as yf
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError(
            "Price download needs the optional extra: pip install 'llm-amnesia[data]'"
        ) from e
    raw = yf.download(
        wanted,
        start=start.isoformat(),
        end=(end + timedelta(days=1)).isoformat(),
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    closes: pd.DataFrame = (
        raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    )
    if not isinstance(raw.columns, pd.MultiIndex):
        closes.columns = wanted[:1]
    closes = closes.sort_index()
    closes.index = pd.DatetimeIndex(closes.index).tz_localize(None).normalize()
    # Today's row is a live price, not a close, until the session ends: drop it, and do not
    # cache a download that reaches today (its last closes may still change).
    now_ny = datetime.now(NEW_YORK)
    last_final = now_ny.date() if now_ny.time() >= time(17, 0) else now_ny.date() - timedelta(1)
    closes = closes[closes.index.date <= last_final]
    if end < last_final:
        closes.to_csv(path)
    return closes


def next_day_returns(
    closes: pd.DataFrame,
    tickers: Sequence[str],
    seen_utc: Sequence[datetime],
    market: str | None = MARKET,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], list[date | None]]:
    """For each (ticker, timestamp): the return from the first close *after* the headline was
    seen to the next close, and the same minus the market's return over that day.

    Starting at the first close after publication means no price move before the headline
    was public can leak into the outcome. Returns (raw, excess, event_session_date).
    """
    sessions = closes.index
    close_ts = np.array(
        [datetime.combine(d.date(), _CLOSE, tzinfo=NEW_YORK).timestamp() for d in sessions]
    )
    raw = np.full(len(tickers), np.nan)
    excess = np.full(len(tickers), np.nan)
    event: list[date | None] = [None] * len(tickers)
    mkt = closes[market].to_numpy(dtype=float) if market and market in closes else None
    cols = {c: closes[c].to_numpy(dtype=float) for c in closes.columns}
    for k, (tick, ts) in enumerate(zip(tickers, seen_utc, strict=True)):
        i = int(np.searchsorted(close_ts, ts.timestamp(), side="right"))
        if i + 1 >= len(sessions) or tick not in cols:
            continue
        px = cols[tick]
        r = px[i + 1] / px[i] - 1.0
        if not np.isfinite(r):
            continue
        raw[k] = r
        event[k] = sessions[i].date()
        if mkt is not None:
            m = mkt[i + 1] / mkt[i] - 1.0
            excess[k] = r - m if np.isfinite(m) else np.nan
        else:
            excess[k] = r
    return raw, excess, event
