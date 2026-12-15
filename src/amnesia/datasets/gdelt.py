"""Build an audit dataset of company headlines from the GDELT DOC 2.0 API.

GDELT (https://www.gdeltproject.org/) monitors world news and allows
"unlimited and unrestricted use for any academic, commercial, or governmental
use of any kind without fee"; any use or redistribution must cite the GDELT
Project and link to its website.

Design rules, because a leakage audit compares *before* with *after*:
- Every (company, month) window is queried the same way, with the same
  sort order and the same cap, so collection never changes across a cutoff.
  `sort=hybridrel` spreads results over the whole window; `datedesc` would
  return only the window's last days.
- Each response is cached on disk, so an interrupted build resumes for free and
  re-runs never hit the API again.
- Requests are spaced at least `min_interval` seconds apart (GDELT asks for one
  every 5 seconds).
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx

GDELT_DOC_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
GDELT_CITATION = "Headlines: The GDELT Project, https://www.gdeltproject.org/"
NEW_YORK = ZoneInfo("America/New_York")
_RATE_LIMIT_MARKER = "Please limit requests"


@dataclass(frozen=True)
class Company:
    name: str
    ticker: str
    aliases: tuple[str, ...] = ()  # used for masking
    query: str | None = None  # GDELT query; default: the quoted name
    match_aliases: tuple[str, ...] | None = None  # aliases that count as a mention; None = all
    exclude: tuple[str, ...] = ()  # phrases that are not the company ("Harrison Ford")

    def gdelt_query(self, language: str = "english") -> str:
        q = self.query or f'"{self.name}"'
        return f"{q} sourcelang:{language}" if language else q

    def title_pattern(self) -> re.Pattern[str]:
        """A headline names the company if it contains the name or a matching alias, as
        written or in capitals ('Apple' and 'APPLE', not 'apple'), or the ticker in an
        unambiguous form ($TICK, (NYSE: TICK))."""
        matched = self.aliases if self.match_aliases is None else self.match_aliases
        forms = {f for n in (self.name, *matched) for f in (n, n.upper())}
        alt = "|".join(re.escape(n) for n in sorted(forms, key=len, reverse=True))
        tick = re.escape(self.ticker)
        return re.compile(rf"(?<![\w])(?:{alt})(?![\w])|\${tick}\b|:\s*{tick}\)")

    def mentioned_in(self, title: str) -> bool:
        if self.exclude:
            title = re.sub(
                "|".join(re.escape(x) for x in self.exclude), " ", title, flags=re.IGNORECASE
            )
        return bool(self.title_pattern().search(title))


def _split(cell: str | None) -> tuple[str, ...]:
    return tuple(a.strip() for a in (cell or "").split(";") if a.strip())


def load_universe(path: str | Path) -> list[Company]:
    """CSV with columns name, ticker[, aliases][, match][, exclude][, query]; lists are
    ';'-separated. `match` names the aliases that count as a mention (if the column exists,
    an empty cell means the name only); without it every alias counts."""
    out: list[Company] = []
    with Path(path).open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        has_match = "match" in (reader.fieldnames or [])
        for row in reader:
            if not row.get("name") or not row.get("ticker"):
                continue
            out.append(
                Company(
                    name=row["name"].strip(),
                    ticker=row["ticker"].strip(),
                    aliases=_split(row.get("aliases")),
                    query=(row.get("query") or "").strip() or None,
                    match_aliases=_split(row.get("match")) if has_match else None,
                    exclude=_split(row.get("exclude")),
                )
            )
    return out


def month_windows(start: date, end: date) -> Iterator[tuple[datetime, datetime]]:
    """[start, end) split into calendar months, in UTC."""
    cur = datetime(start.year, start.month, 1, tzinfo=UTC)
    lo = datetime(start.year, start.month, start.day, tzinfo=UTC)
    stop = datetime(end.year, end.month, end.day, tzinfo=UTC)
    while cur < stop:
        nxt = datetime(cur.year + cur.month // 12, cur.month % 12 + 1, 1, tzinfo=UTC)
        yield max(cur, lo), min(nxt, stop)
        cur = nxt


class GdeltError(RuntimeError):
    pass


@dataclass
class GdeltClient:
    cache_dir: Path = Path(".amnesia/gdelt")
    min_interval: float = 5.5
    max_retries: int = 8
    backoff_s: float = 60.0  # after a 429: 1, 2, 4, … min, capped at max_backoff_s
    max_backoff_s: float = 900.0
    user_agent: str = "amnesia-gdelt/0.1"
    client: httpx.Client | None = None
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    requests_made: int = field(default=0, init=False)
    rate_limited: int = field(default=0, init=False)
    _last: float = field(default=-1e9, init=False)

    def __post_init__(self) -> None:
        self.cache_dir = Path(self.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._http = self.client or httpx.Client(
            timeout=60.0, headers={"User-Agent": self.user_agent}
        )

    def cache_path(self, params: dict[str, str]) -> Path:
        key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:24]
        return self.cache_dir / f"{key}.json"

    def is_cached(self, query: str, start: datetime, end: datetime, maxrecords: int = 250) -> bool:
        return self.cache_path(self._params(query, start, end, maxrecords)).exists()

    def articles(
        self, query: str, start: datetime, end: datetime, maxrecords: int = 250
    ) -> list[dict[str, Any]]:
        params = self._params(query, start, end, maxrecords)
        path = self.cache_path(params)
        if path.exists():
            cached: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
            return cached
        for attempt in range(self.max_retries + 1):
            self._wait()
            try:
                resp = self._http.get(GDELT_DOC_URL, params=params)
            except httpx.TransportError:
                if attempt == self.max_retries:
                    raise
                self.sleep(10.0 * (attempt + 1))
                continue
            self.requests_made += 1
            body = resp.text
            if resp.status_code == 429 or _RATE_LIMIT_MARKER in body[:200]:
                self.rate_limited += 1
                self.sleep(min(self.backoff_s * 2**attempt, self.max_backoff_s))
                continue
            if resp.status_code >= 400:
                raise GdeltError(f"GDELT returned {resp.status_code}: {body[:200]}")
            arts = _parse_articles(body)
            path.write_text(json.dumps(arts), encoding="utf-8")
            return arts
        raise GdeltError(f"GDELT kept rate-limiting after {self.max_retries} retries")

    def _params(
        self, query: str, start: datetime, end: datetime, maxrecords: int
    ) -> dict[str, str]:
        return {
            "query": query,
            "mode": "artlist",
            "format": "json",
            "sort": "hybridrel",
            "maxrecords": str(maxrecords),
            "startdatetime": start.strftime("%Y%m%d%H%M%S"),
            "enddatetime": end.strftime("%Y%m%d%H%M%S"),
        }

    def _wait(self) -> None:
        gap = self.clock() - self._last
        if gap < self.min_interval:
            self.sleep(self.min_interval - gap)
        self._last = self.clock()


def _parse_articles(body: str) -> list[dict[str, Any]]:
    if not body.strip():
        return []
    try:
        data = json.loads(body)
    except json.JSONDecodeError as e:
        # GDELT answers some malformed queries with a plain-text explanation
        raise GdeltError(f"GDELT did not return JSON: {body[:200]}") from e
    arts = data.get("articles", []) if isinstance(data, dict) else []
    return [a for a in arts if isinstance(a, dict) and a.get("title") and a.get("seendate")]


# ------------------------------------------------------------------ cleaning

_SPACE_BEFORE = re.compile(r"\s+([,.;:!?%)])")
_SPACE_AFTER = re.compile(r"([($])\s+")
_APOS = re.compile(r"\s+'\s*(s|t|re|ve|ll|d|m)\b", re.IGNORECASE)
_DOTCOM = re.compile(r"\b(\w+)\s\.\s(com|net|org|io)\b", re.IGNORECASE)
_JUNK = re.compile(r"[�​ ]+")


def clean_title(title: str) -> str:
    """Undo GDELT's tokenised spacing: 'Nvidia , Inc . ' → 'Nvidia, Inc.'."""
    t = _JUNK.sub(" ", title)
    t = _DOTCOM.sub(r"\1.\2", t)
    t = _APOS.sub(r"'\1", t)
    t = re.sub(r"(\d)\s+\.\s*(\d)", r"\1.\2", t)  # "3 . 5" → "3.5", not "2025. 5 ways"
    t = _SPACE_BEFORE.sub(r"\1", t)
    t = _SPACE_AFTER.sub(r"\1", t)
    t = re.sub(r"\s{2,}", " ", t).strip(" -|")
    return t


def _norm_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def seen_at(seendate: str) -> datetime:
    """'20250113T153000Z' → aware UTC datetime."""
    return datetime.strptime(seendate, "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)


def _stable_rank(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


@dataclass(frozen=True)
class Headline:
    company: Company
    title: str
    url: str
    domain: str
    seen_utc: datetime

    @property
    def id(self) -> str:
        return (
            "gdelt-" + hashlib.sha256(f"{self.company.ticker}|{self.url}".encode()).hexdigest()[:12]
        )

    @property
    def date_ny(self) -> date:
        return self.seen_utc.astimezone(NEW_YORK).date()


def dedupe_titles(headlines: Iterable[Headline]) -> list[Headline]:
    """Keep the first sighting of each headline per company (case and punctuation ignored)."""
    seen: set[tuple[str, str]] = set()
    out: list[Headline] = []
    for h in sorted(headlines, key=lambda h: (h.seen_utc, h.url)):
        key = (h.company.ticker, _norm_key(h.title))
        if key not in seen:
            seen.add(key)
            out.append(h)
    return out


def sample_per_month(headlines: Iterable[Headline], per_window: int) -> list[Headline]:
    """Up to `per_window` headlines per (company, calendar month in UTC), chosen by a stable
    hash of ticker, URL and title, so the choice never depends on a source's ranking."""
    groups: dict[tuple[str, int, int], list[Headline]] = {}
    for h in headlines:
        groups.setdefault((h.company.ticker, h.seen_utc.year, h.seen_utc.month), []).append(h)
    out: list[Headline] = []
    for (ticker, _, _), hs in groups.items():
        hs.sort(key=lambda h: _stable_rank(ticker, h.url, h.title))
        out.extend(hs[:per_window])
    out.sort(key=lambda h: (h.seen_utc, h.company.ticker))
    return out


def collect_headlines(
    companies: Sequence[Company],
    start: date,
    end: date,
    per_window: int = 8,
    client: GdeltClient | None = None,
    maxrecords: int = 250,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> list[Headline]:
    """Query each (company, month), keep headlines that name the company, drop duplicate
    headlines, and keep up to `per_window` per window chosen by a stable hash (not by
    GDELT's ranking, which could drift over time)."""
    gd = client or GdeltClient()
    windows = list(month_windows(start, end))
    total = len(companies) * len(windows)
    done = 0
    cands: list[Headline] = []
    for co in companies:
        for lo, hi in windows:
            arts = gd.articles(co.gdelt_query(), lo, hi, maxrecords)
            done += 1
            if on_progress:
                on_progress(done, total, f"{co.ticker} {lo:%Y-%m}")
            for a in arts:
                title = clean_title(str(a["title"]))
                if len(title) < 15 or not co.mentioned_in(title):
                    continue
                try:
                    ts = seen_at(str(a["seendate"]))
                except ValueError:
                    continue
                if lo <= ts < hi:
                    cands.append(
                        Headline(co, title, str(a.get("url", "")), str(a.get("domain", "")), ts)
                    )
    return sample_per_month(dedupe_titles(cands), per_window)
