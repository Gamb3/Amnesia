"""Company headlines from GDELT's bulk GKG 2.1 files: no API, no rate limit.

GDELT publishes one Global Knowledge Graph file every 15 minutes at
data.gdeltproject.org/gdeltv2/YYYYMMDDHHMMSS.gkg.csv.zip (about 5-6 MB zipped,
1,000-1,500 English web articles). Column 26 holds each article's <PAGE_TITLE>.
GDELT allows "unlimited and unrestricted use ... without fee"; cite the GDELT
Project and link to https://www.gdeltproject.org/.

The builder reads a fixed set of slots each day (by default 00:00, 06:00, 12:00
and 18:00 UTC), keeps titles that name a company in the universe, drops known
noise, and samples a fixed number per company per month. Every day is read the
same way, so the collection never changes across a model's cutoff.

Only the matching titles of each file are cached (as small JSON files, keyed by
the universe), so an interrupted build resumes where it stopped and the zips are
never stored.
"""

from __future__ import annotations

import hashlib
import html
import io
import json
import re
import threading
import time
import zipfile
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from amnesia.datasets.gdelt import (
    Company,
    Headline,
    clean_title,
    dedupe_titles,
    sample_per_month,
)

GKG_URL = "https://data.gdeltproject.org/gdeltv2/{ts}.gkg.csv.zip"
DEFAULT_SLOTS = (0, 6, 12, 18)
FALLBACK_MINUTES = (0, 15, 30, 45)  # a missing or empty file is replaced by the next one
EXTRACT_VERSION = "1"  # bump when extraction changes, to invalidate caches
_TITLE = re.compile(r"<PAGE_TITLE>(.*?)</PAGE_TITLE>", re.DOTALL)


class GkgError(RuntimeError):
    pass


def slot_times(start: date, end: date, hours: Sequence[int] = DEFAULT_SLOTS) -> list[datetime]:
    """Every `hours` slot (UTC) of every day in [start, end)."""
    out: list[datetime] = []
    d = start
    while d < end:
        out.extend(datetime(d.year, d.month, d.day, h, tzinfo=UTC) for h in sorted(hours))
        d += timedelta(days=1)
    return out


# ------------------------------------------------------------------ parsing


def parse_gkg(raw: bytes) -> Iterator[tuple[str, str, str, str]]:
    """(DATE, domain, URL, title) for each web article in an unzipped GKG file."""
    for line in raw.decode("utf-8", "replace").split("\n"):
        f = line.split("\t")
        if len(f) < 27 or f[2] != "1":  # collection 1 = web articles
            continue
        m = _TITLE.search(f[26])
        if m:
            yield f[1], f[3], f[4], html.unescape(m.group(1))


def unzip(data: bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = z.namelist()
        return z.read(names[0]) if names else b""


_SUFFIX = re.compile(r"\s+[|–—-]\s+([^|–—]{2,60})$")


def strip_site_suffix(title: str, domain: str) -> str:
    """'Nvidia beats estimates - Reuters' → 'Nvidia beats estimates' (when the suffix
    names the site; 'Apple jumps - here's why' is kept)."""
    dom = re.sub(r"[^a-z0-9]", "", domain.lower())
    for _ in range(2):
        m = _SUFFIX.search(title)
        if not m or m.start() < 15:
            break
        words = re.findall(r"[a-z0-9]+", m.group(1).lower())
        if not (words and len(words) <= 6 and any(len(w) >= 3 and w in dom for w in words)):
            break
        title = title[: m.start()]
    return title


def extract_mentions(raw: bytes, companies: Sequence[Company]) -> list[dict[str, Any]]:
    """Articles in an unzipped GKG file whose title names a company in the universe."""
    pats = [(c.ticker, c) for c in companies]
    out: list[dict[str, Any]] = []
    for seen, domain, url, title in parse_gkg(raw):
        t = strip_site_suffix(clean_title(title), domain)
        tickers = [tk for tk, c in pats if c.mentioned_in(t)]
        if tickers:
            out.append({"date": seen, "domain": domain, "url": url, "title": t, "tickers": tickers})
    return out


def universe_key(companies: Sequence[Company]) -> str:
    spec = [
        [c.name, c.ticker, list(c.aliases), c.match_aliases, list(c.exclude)] for c in companies
    ]
    payload = json.dumps([EXTRACT_VERSION, spec], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


# ------------------------------------------------------------------ noise

_EXCHANGE_TAG = re.compile(
    r"\((?:NASDAQ|NYSE|NYSEARCA|NYSEAMERICAN|AMEX|BATS|OTC\w*)\s*:\s*[\w.-]+\)"
)
_HOLDINGS = re.compile(
    r"(?i)\b(?:shares? of|stake in|position in|holdings in|shares? (?:sold|bought|acquired|"
    r"purchased) by|(?:stock|share) position|stock holdings)\b"
)
_ANALYST_WORDS = re.compile(
    r"(?i)\b(?:price targets?|PT|ratings?|upgrade[sd]?|downgrade[sd]?|overweight|underweight|"
    r"outperform|underperform|equal[- ]weight|market perform|sector perform|initiate[sd]?|"
    r"coverage|reiterate[sd]?|analysts?|top picks?|neutral)\b"
)
_ATTRIBUTION_BEFORE = re.compile(r"(?i)\b(?:at|by|from|per|says|according to|via)\s+(?:the\s+)?$")
_ATTRIBUTION_AFTER = re.compile(
    r"(?i)^(?:'s?)?(?:\s+(?:analysts?|strategists?|economists?|research|securities))?\s+"
    r"(?:upgrades|downgrades|raises|lifts|boosts|hikes|cuts|lowers|trims|reiterates|initiates|"
    r"maintains|starts|resumes|sees|says|keeps|names|adds|removes|picks|likes|rates|reaffirms|"
    r"bumps|slashes|ups|sets|expects|turns)\b"
)
_SHOPPING = re.compile(
    r"(?i)\b(?:(?:best|early|top|today's)\s+(?:\w+\s+)?deals?|deals? (?:on|of the day|alert)|"
    r"\d{1,2}% off|on sale|coupons?|promo codes?|bargains?|cheapest|lowest price|"
    r"record low price|price drop|save \$\d[\d,.]*)\b"
)
_VIEWING = re.compile(
    r"(?i)\b(?:trailer|where to watch|how to watch|streaming (?:now|on)|now streaming|"
    r"episode \d+|recap)\b"
)


def _attribution_only(title: str, company: Company) -> bool:
    """True when every mention of `company` credits it as the source of an analyst call
    ('… price target raised at Citigroup', 'Goldman Sachs upgrades Nvidia')."""
    if not _ANALYST_WORDS.search(title):
        return False
    mentions = list(company.title_pattern().finditer(title))
    if not mentions:
        return False
    for m in mentions:
        before, after = title[: m.start()][-30:], title[m.end() : m.end() + 40]
        if not (_ATTRIBUTION_BEFORE.search(before) or _ATTRIBUTION_AFTER.search(after)):
            return False
    return True


def noise_reason(title: str, company: Company) -> str | None:
    """Why a headline says nothing about `company` itself, or None if it may."""
    if _EXCHANGE_TAG.search(title) and _HOLDINGS.search(title):
        return "holdings notice"
    if _attribution_only(title, company):
        return "company is the analyst"
    if _SHOPPING.search(title):
        return "shopping"
    if _VIEWING.search(title):
        return "viewing guide"
    if len(title) < 15:
        return "too short"
    return None


# ------------------------------------------------------------------ download


@dataclass
class GkgClient:
    cache_dir: Path = Path(".amnesia/gkg")
    max_retries: int = 4
    user_agent: str = "amnesia-gdelt/0.1"
    client: httpx.Client | None = None
    sleep: Callable[[float], None] = time.sleep
    now: Callable[[], datetime] = lambda: datetime.now(UTC)
    downloads: int = field(default=0, init=False)
    bytes_downloaded: int = field(default=0, init=False)
    missing: int = field(default=0, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        self.cache_dir = Path(self.cache_dir)
        self._http = self.client or httpx.Client(
            timeout=120.0, headers={"User-Agent": self.user_agent}, follow_redirects=True
        )

    def cache_path(self, slot: datetime, key: str) -> Path:
        return self.cache_dir / key / f"{slot:%Y%m%d%H%M%S}.json"

    def slot(self, slot: datetime, companies: Sequence[Company], key: str) -> dict[str, Any]:
        """Mentions in the file for `slot` (or the next one that hour if it is missing)."""
        path = self.cache_path(slot, key)
        if path.exists():
            cached: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
            return cached
        record: dict[str, Any] = {"slot": f"{slot:%Y%m%d%H%M%S}", "file": None, "mentions": []}
        for minutes in FALLBACK_MINUTES:
            ts = slot + timedelta(minutes=minutes)
            data = self._download(ts)
            if not data:
                continue
            try:
                raw = unzip(data)
            except zipfile.BadZipFile:
                continue
            if not raw:
                continue
            record["file"] = f"{ts:%Y%m%d%H%M%S}"
            record["mentions"] = extract_mentions(raw, companies)
            break
        if record["file"] is None:
            with self._lock:
                self.missing += 1
            if slot > self.now() - timedelta(days=1):
                return record  # may still be published: do not remember it as missing
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record), encoding="utf-8")
        tmp.replace(path)
        return record

    def _download(self, ts: datetime) -> bytes | None:
        url = GKG_URL.format(ts=f"{ts:%Y%m%d%H%M%S}")
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._http.get(url)
            except httpx.TransportError:
                if attempt == self.max_retries:
                    raise
                self.sleep(5.0 * (attempt + 1))
                continue
            if resp.status_code == 404:
                return None
            if resp.status_code >= 500 or resp.status_code == 429:
                if attempt == self.max_retries:
                    raise GkgError(f"{url} returned {resp.status_code}")
                self.sleep(5.0 * (attempt + 1))
                continue
            if resp.status_code >= 400:
                raise GkgError(f"{url} returned {resp.status_code}")
            with self._lock:
                self.downloads += 1
                self.bytes_downloaded += len(resp.content)
            return resp.content
        return None  # pragma: no cover


# ------------------------------------------------------------------ collection


@dataclass
class GkgStats:
    slots: int = 0
    slots_missing: int = 0
    mentions: int = 0
    dropped: Counter[str] = field(default_factory=Counter)
    duplicates: int = 0
    kept: int = 0


def headlines_from_records(
    records: Iterable[dict[str, Any]], companies: Sequence[Company], stats: GkgStats
) -> list[Headline]:
    by_ticker = {c.ticker: c for c in companies}
    cands: list[Headline] = []
    for rec in records:
        stats.slots += 1
        stats.slots_missing += rec["file"] is None
        for m in rec["mentions"]:
            seen = datetime.strptime(m["date"], "%Y%m%d%H%M%S").replace(tzinfo=UTC)
            for tk in m["tickers"]:
                co = by_ticker.get(tk)
                if co is None:
                    continue
                stats.mentions += 1
                reason = noise_reason(m["title"], co)
                if reason:
                    stats.dropped[reason] += 1
                    continue
                cands.append(Headline(co, m["title"], m["url"], m["domain"], seen))
    unique = dedupe_titles(cands)
    stats.duplicates = len(cands) - len(unique)
    return unique


def collect_gkg_headlines(
    companies: Sequence[Company],
    start: date,
    end: date,
    per_window: int = 8,
    slots: Sequence[int] = DEFAULT_SLOTS,
    client: GkgClient | None = None,
    workers: int = 4,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> tuple[list[Headline], GkgStats]:
    """Read every slot in [start, end), keep headlines that name a company and are not
    noise, drop repeats, and sample up to `per_window` per company per month."""
    gk = client or GkgClient()
    key = universe_key(companies)
    times = slot_times(start, end, slots)
    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(gk.slot, t, companies, key): t for t in times}
        for done, fut in enumerate(as_completed(futures), 1):
            records.append(fut.result())
            if on_progress:
                on_progress(done, len(times), f"{futures[fut]:%Y-%m-%d %H:%M}")
    records.sort(key=lambda r: str(r["slot"]))
    stats = GkgStats()
    heads = sample_per_month(headlines_from_records(records, companies, stats), per_window)
    stats.kept = len(heads)
    return heads, stats
