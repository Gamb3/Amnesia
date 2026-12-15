"""Synthetic demo dataset: invented companies, headlines with planted sentiment.

Nothing here touches the network or refers to a real company. The planted
signal is stationary across the cutoff, so an honest model shows no decay by
construction, and any decay a probe finds comes from the model, not the data.

outcome = BETA · sentiment + GAMMA · company_drift + NOISE · ε
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from amnesia.data import CutoffLike, CutoffRange

# The lexicon is shared with the fake models so that "reading the text" is
# well defined. Real models obviously read far more than this.
POSITIVE_WORDS = frozenset(
    {"beats", "raises", "record", "wins", "upgraded", "strong", "expands", "surges", "tops"}
)
NEGATIVE_WORDS = frozenset(
    {"misses", "cuts", "probe", "warns", "weak", "downgraded", "loss", "recalls", "slumps"}
)

_POS_PHRASES = (
    "beats estimates",
    "raises guidance",
    "posts record revenue",
    "wins major contract",
    "upgraded by analysts",
    "reports strong demand",
    "expands margins",
    "surges on new orders",
    "tops forecasts",
)
_NEG_PHRASES = (
    "misses estimates",
    "cuts guidance",
    "faces regulatory probe",
    "warns of slowdown",
    "reports weak demand",
    "downgraded by analysts",
    "posts surprise loss",
    "recalls flagship units",
    "slumps on order delays",
)
_NEU_PHRASES = (
    "schedules investor day",
    "appoints new CFO",
    "announces board changes",
    "files quarterly report",
    "to present at industry conference",
    "opens new office",
    "completes debt refinancing",
)
_NUMBER_FRAGMENTS = (
    "with revenue of ${a}.{b} billion",
    "as volumes reach {n},{c:03d} units",
    "with {p}% of sales from services",
    "after a ${a}{b}0 million deal",
)

_NAME_HEADS = (
    "Nor", "Vel", "Kas", "Bri", "Tal", "Oru", "Zen", "Mar", "Quo", "Lys",
    "Hal", "Cor", "Dra", "Fen", "Ive", "Jor", "Pell", "Sar", "Tov", "Ux",
)  # fmt: skip
_NAME_TAILS = ("vane", "dex", "mora", "tiq", "lith", "nova", "quist", "ara", "brook", "wyn",
               "tera", "mont", "gard", "stel", "ven")  # fmt: skip
_NAME_SUFFIX = ("Systems", "Holdings", "Labs", "Industries", "Group", "Dynamics", "Foods",
                "Energy", "Robotics", "Therapeutics")  # fmt: skip
_FIRST = ("Mara", "Idris", "Selene", "Tomas", "Juno", "Anouk", "Bram", "Cleo", "Davin", "Eira",
          "Farid", "Greta", "Hollis", "Ines", "Kofi", "Liesel")  # fmt: skip
_LAST = ("Quill", "Hartvig", "Okonde", "Strand", "Vellacott", "Ardent", "Bexley", "Calloway",
         "Durrant", "Esposito", "Fairweather", "Grimaldi", "Haverford", "Ilves")  # fmt: skip
_CITIES = ("Port Ellery", "Wexmoor", "Caldera Bay", "Northfen", "Lowmarsh", "Saint Orrin")
_PRODUCT_HEADS = ("Orb", "Kel", "Nim", "Quor", "Tess", "Van", "Strat", "Lum", "Zep", "Arc", "Pyx",
                  "Hel", "Brio", "Cyra", "Dax", "Evo")  # fmt: skip
_PRODUCT_TAILS = ("ix", "vara", "balt", "ra", "aline", "tor", "on", "yx", "ium", "elle", "ari",
                  "ode")  # fmt: skip

_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August",
           "September", "October", "November", "December")  # fmt: skip

BETA = 0.004  # return per unit of sentiment
GAMMA = 0.003  # return per unit of company drift
NOISE = 0.03  # idiosyncratic noise


@dataclass(frozen=True)
class Company:
    name: str
    ticker: str
    ceo: str
    product: str
    city: str
    drift: float  # standardised long-run tendency; "reputation" a model might know

    @property
    def aliases(self) -> list[str]:
        return [self.ceo, self.product, self.city]


def make_companies(n: int, rng: np.random.Generator) -> list[Company]:
    names: set[str] = set()
    tickers: set[str] = set()
    out: list[Company] = []
    products: set[str] = set()
    ceos: set[str] = set()
    if n > 150:
        raise ValueError("make_companies supports at most 150 companies (finite name pool)")
    while len(out) < n:
        head = str(rng.choice(_NAME_HEADS))
        tail = str(rng.choice(_NAME_TAILS))
        stem = head + tail
        name = f"{stem} {rng.choice(_NAME_SUFFIX)}"
        if name in names or stem in {c.name.split()[0] for c in out}:
            continue
        ticker = (stem[:3] + tail[-1]).upper()
        if ticker in tickers:
            ticker = (stem[:2] + tail[:2]).upper()
        if ticker in tickers:
            ticker = (head[0] + tail[:3]).upper()
        product = f"{rng.choice(_PRODUCT_HEADS)}{rng.choice(_PRODUCT_TAILS)}"
        ceo = f"{rng.choice(_FIRST)} {rng.choice(_LAST)}"
        if ticker in tickers or product in products or ceo in ceos:
            continue
        names.add(name)
        tickers.add(ticker)
        products.add(product)
        ceos.add(ceo)
        out.append(
            Company(
                name=name,
                ticker=ticker,
                ceo=ceo,
                product=product,
                city=str(rng.choice(_CITIES)),
                drift=float(rng.standard_normal()),
            )
        )
    return out


def _date_fragment(d: date, rng: np.random.Generator) -> str:
    q = (d.month - 1) // 3 + 1
    kind = rng.integers(3)
    if kind == 0:
        return f"in Q{q} {d.year}"
    if kind == 1:
        return f"on {_MONTHS[d.month - 1]} {d.day}, {d.year}"
    return f"for fiscal {d.year}"


def _number_fragment(rng: np.random.Generator) -> str:
    tpl = str(rng.choice(_NUMBER_FRAGMENTS))
    return tpl.format(
        a=int(rng.integers(1, 9)),
        b=int(rng.integers(0, 9)),
        n=int(rng.integers(10, 99)),
        c=int(rng.integers(0, 999)),
        p=int(rng.integers(5, 60)),
    )


def _subject(c: Company, rng: np.random.Generator) -> str:
    r = rng.random()
    if r < 0.62:
        return c.name
    if r < 0.72:
        return f"{c.name} (NASDAQ: {c.ticker})"
    if r < 0.80:
        return f"${c.ticker}"
    if r < 0.88:
        return f"{c.product} maker"  # alias only, entity never named
    if r < 0.94:
        return f"{c.city}-based {c.name}"
    return f"CEO {c.ceo} says {c.name}"


def make_demo_dataset(
    n_items: int = 3000,
    n_companies: int = 100,
    start: str = "2022-01-01",
    end: str = "2025-12-31",
    cutoff: CutoffLike = ("2024-06-01", "2024-12-31"),
    seed: int = 0,
    include_aliases: bool = True,
) -> pd.DataFrame:
    """Generate a synthetic headline dataset following the amnesia data contract.

    `cutoff` is not used to generate data (the data is stationary); it is stored
    in `df.attrs["cutoff"]` so demos can pass it to the fake leaky model.
    """
    rng = np.random.default_rng(seed)
    companies = make_companies(n_companies, rng)
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    span = (d1 - d0).days

    rows: list[dict[str, object]] = []
    for i in range(n_items):
        c = companies[int(rng.integers(n_companies))]
        d = d0 + timedelta(days=int(rng.integers(span + 1)))

        tone = int(rng.choice([-1, 0, 1], p=[0.35, 0.3, 0.35]))
        phrases: list[str] = []
        sentiment = 0
        if tone == 0:
            phrases.append(str(rng.choice(_NEU_PHRASES)))
        else:
            n_ph = 1 + int(rng.random() < 0.35)
            for _ in range(n_ph):
                pool = _POS_PHRASES if tone > 0 else _NEG_PHRASES
                ph = str(rng.choice(pool))
                if ph not in phrases:
                    phrases.append(ph)
                    sentiment += tone
            if rng.random() < 0.15:  # mixed news
                ph = str(rng.choice(_NEG_PHRASES if tone > 0 else _POS_PHRASES))
                phrases.append(ph)
                sentiment -= tone

        text = f"{_subject(c, rng)} {' and '.join(phrases)}"
        if rng.random() < 0.55:
            text += f" {_date_fragment(d, rng)}"
        if rng.random() < 0.45:
            text += f" {_number_fragment(rng)}"

        outcome = BETA * sentiment + GAMMA * c.drift + NOISE * float(rng.standard_normal())
        rows.append(
            {
                "id": f"syn-{i:05d}",
                "text": text,
                "date": d,
                "entity": c.name,
                "ticker": c.ticker,
                "aliases": c.aliases if include_aliases else [],
                "outcome": round(outcome, 6),
            }
        )

    df = pd.DataFrame(rows)
    cr = CutoffRange.parse(cutoff)
    df.attrs["cutoff"] = (cr.start.isoformat(), cr.end.isoformat())
    df.attrs["companies"] = [c.name for c in companies]
    return df
