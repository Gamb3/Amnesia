"""Progressive text masking: entities → +dates → +numbers.

Masking is never perfect. A product name, a CEO, a city or a distinctive
number can still identify a company or an event. That is why every item can
carry `aliases`, and why the Mask probe reports *coverage*: the share of
items where a level actually replaced something.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

from amnesia.data import Item

Level = Literal["entities", "dates", "numbers"]
LEVELS: tuple[Level, ...] = ("entities", "dates", "numbers")

_LEGAL_SUFFIXES = (
    r"Inc\.?", r"Incorporated", r"Corp\.?", r"Corporation", r"Co\.?", r"Company", r"Ltd\.?",
    r"Limited", r"plc", r"PLC", r"LLC", r"L\.?P\.?", r"AG", r"S\.?A\.?", r"N\.?V\.?", r"SE",
    r"Holdings?", r"Group",
)  # fmt: skip
_SUFFIX_RE = re.compile(r",?\s+(?:" + "|".join(_LEGAL_SUFFIXES) + r")\s*$")
_EXCHANGES = r"(?:NYSE(?:\s+American)?|NASDAQ|Nasdaq|AMEX|LSE|TSX|TSXV|ASX|HKEX|OTC|Euronext|XETRA)"

_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?"
    r"|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
)
_YEAR = r"(?:19|20)\d{2}"
_DATE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p)
    for p in (
        r"\b\d{4}-\d{2}-\d{2}\b",  # ISO
        r"\b\d{1,2}/\d{1,2}/(?:\d{4}|\d{2})\b",  # 3/14/2024
        # March 4, 2024 · March 4th · 4 March 2024 · March 2024 · March
        rf"\b(?:\d{{1,2}}(?:st|nd|rd|th)?\s+)?{_MONTH}"
        rf"(?:\s+\d{{1,2}}(?:st|nd|rd|th)?\b)?(?:,?\s+{_YEAR})?(?![\w])",
        r"(?i:\b(?:Q[1-4]|[1-4]Q|H[12]|(?:first|second|third|fourth)[- ]quarter)"
        rf"(?:\s*(?:of\s+)?(?:FY)?\s?'?(?:{_YEAR}|\d{{2}}))?\b)",
        rf"(?i:\bfiscal(?:\s+year)?\s+{_YEAR}\b)",
        r"(?i:\bFY\s?'?(?:19|20)?\d{2}\b)",
        r"\b(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b",
        r"\b(?:199\d|20[0-3]\d)\b",  # bare years
    )
)
_NUMBER_RE = re.compile(
    r"(?<![\w.])[$€£¥]?\s?\d+(?:[.,]\d+)*"
    r"(?:\s?(?:%|percent\b|bps\b|basis points\b|x\b))?"
    r"(?:\s?(?:million|billion|trillion|mn|bn|m|b|k)\b)?"
    r"(?![\w])"
)


@dataclass(frozen=True)
class MaskResult:
    text: str
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def changed(self) -> bool:
        return any(self.counts.values())


@dataclass(frozen=True)
class Masker:
    """Masks an item's text up to a given level (levels are cumulative).

    `global_terms` are masked in every item (e.g. competitors, an index name);
    each item's own `entity`, `aliases` and `ticker` are always masked at the
    `entities` level.
    """

    entity_placeholder: str = "Company X"
    date_placeholder: str = "[DATE]"
    number_placeholder: str = "[NUM]"
    global_terms: tuple[str, ...] = ()
    strip_legal_suffix: bool = True
    min_bare_ticker_len: int = 3  # "C" or "T" alone are too ambiguous to mask as tickers

    def mask(self, item: Item, level: Level) -> MaskResult:
        if level not in LEVELS:
            raise ValueError(f"unknown mask level {level!r}; choose from {LEVELS}")
        upto = LEVELS[: LEVELS.index(level) + 1]
        text = item.text
        counts: dict[str, int] = {}
        if "entities" in upto:
            text, counts["entities"] = self._mask_entities(item, text)
        if "dates" in upto:
            n_total = 0
            for pat in _DATE_PATTERNS:
                text, n = pat.subn(self.date_placeholder, text)
                n_total += n
            counts["dates"] = n_total
        if "numbers" in upto:
            text, counts["numbers"] = _NUMBER_RE.subn(self.number_placeholder, text)
        return MaskResult(_tidy(text), counts)

    def entity_terms(self, item: Item) -> list[str]:
        terms = {item.entity.strip(), *(a.strip() for a in item.aliases), *self.global_terms}
        if self.strip_legal_suffix:
            short = _SUFFIX_RE.sub("", item.entity.strip())
            if len(short) >= 3 and short != item.entity.strip():
                terms.add(short)
        return sorted((t for t in terms if t), key=len, reverse=True)

    def _mask_entities(self, item: Item, text: str) -> tuple[str, int]:
        n_total = 0
        if item.ticker:
            tick = re.escape(item.ticker.strip())
            # "(NASDAQ: ABCD)" is dropped entirely and "$ABCD" becomes the placeholder
            text, n = re.subn(rf"\s*\(\s*{_EXCHANGES}\s*:\s*{tick}\s*\)", "", text)
            n_total += n
            text, n = re.subn(rf"(?<![\w$])\${tick}(?![\w])", self.entity_placeholder, text)
            n_total += n
        # names before bare tickers: masking the "T" of AT&T first would break the name
        pat = _terms_pattern(tuple(self.entity_terms(item)))
        if pat is not None:
            text, n = pat.subn(self.entity_placeholder, text)
            n_total += n
        if item.ticker and len(item.ticker.strip()) >= self.min_bare_ticker_len:
            tick = re.escape(item.ticker.strip())
            text, n = re.subn(rf"(?<![\w$&])\b{tick}(?![\w&])", self.entity_placeholder, text)
            n_total += n
        return text, n_total


@lru_cache(maxsize=4096)
def _terms_pattern(terms: tuple[str, ...]) -> re.Pattern[str] | None:
    if not terms:
        return None
    alt = "|".join(re.escape(t) for t in terms)
    return re.compile(rf"(?<![\w])(?:{alt})(?![\w])", re.IGNORECASE)


def _tidy(text: str) -> str:
    return re.sub(r"[ \t]{2,}", " ", text).strip()


@dataclass(frozen=True)
class Coverage:
    """Share of items where a masking level replaced at least one span."""

    level: str
    share: float
    n_items: int


def coverage(results: Sequence[MaskResult], kind: str) -> Coverage:
    n = len(results)
    hit = sum(1 for r in results if r.counts.get(kind, 0) > 0)
    return Coverage(kind, hit / n if n else 0.0, n)


def mask_all(items: Iterable[Item], level: Level, masker: Masker | None = None) -> list[MaskResult]:
    m = masker or Masker()
    return [m.mask(it, level) for it in items]


# TODO(v0.2): optional NER masker behind the [ner] extra (spaCy ORG/PERSON/GPE spans),
# to catch competitors and people the dataframe does not list as aliases.
