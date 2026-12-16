"""Draw the README figures from the offline synthetic demo (no network, no API keys).

    uv run python scripts/make_figures.py

Writes light and dark SVGs to docs/img/. The numbers come from exactly what
`amnesia demo --model all` runs: 4,000 synthetic headlines, seed 0.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from datetime import date
from html import escape
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

from amnesia import Audit, probes
from amnesia.predictors import FakeDistractedModel, FakeHonestModel, FakeLeakyModel
from amnesia.synthetic import make_demo_dataset

OUT = Path(__file__).resolve().parents[1] / "docs" / "img"
FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'
W, H = 760, 380


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    ink: str
    ink2: str
    grid: str
    axis: str
    band: str
    border: str
    s1: str  # categorical slot 1 (blue)
    s2: str  # categorical slot 2 (orange)


LIGHT = Theme(
    "light", "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f2f2f2",
    "rgba(11,11,11,0.10)", "#257de0", "#f47230",
)  # fmt: skip
DARK = Theme(
    "dark", "#191919", "#efefef", "#9c9c9c", "#303030", "#474747", "#242424",
    "rgba(255,255,255,0.10)", "#338ced", "#e76624",
)  # fmt: skip


def text(x: float, y: float, s: str, t: Theme, *, size: int = 12, ink: str | None = None,
         anchor: str = "start", weight: int = 400) -> str:  # fmt: skip
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
        f'fill="{ink or t.ink2}" text-anchor="{anchor}">{escape(s)}</text>'
    )


def frame(t: Theme, title: str, subtitle: str, body: list[str], desc: str) -> str:
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
            f'viewBox="0 0 {W} {H}" role="img" font-family=\'{FONT}\'>',
            f"<title>{escape(title)}</title><desc>{escape(desc)}</desc>",
            f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="8" '
            f'fill="{t.surface}" stroke="{t.border}"/>',
            text(24, 34, title, t, size=16, ink=t.ink, weight=600),
            text(24, 56, subtitle, t, size=13),
            *body,
            "</svg>",
        ]
    )


# ------------------------------------------------------------------ data


def demo_data() -> tuple[pd.DataFrame, dict[str, dict[str, float]], tuple[date, date]]:
    df = make_demo_dataset(n_items=4000, seed=0)
    lo, hi = (date.fromisoformat(d) for d in df.attrs["cutoff"])
    models: dict[str, FakeHonestModel | FakeDistractedModel] = {
        "Honest": FakeHonestModel(),
        "Distracted": FakeDistractedModel.from_dataset(df),
        "Leaky": FakeLeakyModel.from_dataset(df),
    }
    quarters = pd.PeriodIndex(pd.to_datetime(df["date"]), freq="Q")
    rows = []
    mask: dict[str, dict[str, float]] = {}
    for name, model in models.items():
        p = [model.predict(x, d) for x, d in zip(df["text"], df["date"], strict=True)]
        frame_ = pd.DataFrame({"q": quarters, "p": p, "y": df["outcome"]})
        for q, g in frame_.groupby("q"):
            rows.append({"model": name, "q": q, "ic": float(spearmanr(g.p, g.y)[0])})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rep = Audit(model, df, (lo, hi), n_boot=1000, seed=0).run([probes.Mask()])
        est = rep.finding("Mask").estimates
        mask[name] = {
            "pre": est["delta_pre_entities"].value,
            "post": est["delta_post_entities"].value,
            "lookahead": est["lookahead_entities"].value,
        }
    return pd.DataFrame(rows), mask, (lo, hi)


# ------------------------------------------------------------------ figure 1


def cutoff_decay(ic: pd.DataFrame, cutoff: tuple[date, date], t: Theme) -> str:
    x0, x1, y0, y1 = 64, W - 128, 84, H - 48
    d0, d1 = date(2022, 1, 1), date(2026, 1, 1)
    vmax = 0.7

    def sx(d: date) -> float:
        return x0 + (d - d0).days / (d1 - d0).days * (x1 - x0)

    def sy(v: float) -> float:
        return y1 - v / vmax * (y1 - y0)

    body: list[str] = []
    # cutoff band under everything, named at its top
    bx0, bx1 = sx(cutoff[0]), sx(cutoff[1])
    body.append(f'<rect x="{bx0:.1f}" y="{y0}" width="{bx1 - bx0:.1f}" '
                f'height="{y1 - y0}" fill="{t.band}"/>')  # fmt: skip
    body.append(text((bx0 + bx1) / 2, y0 - 8, "model cutoff range", t, anchor="middle"))
    for v in (0.0, 0.2, 0.4, 0.6):
        y = sy(v)
        color = t.axis if v == 0 else t.grid
        body.append(f'<line x1="{x0}" x2="{x1}" y1="{y:.1f}" y2="{y:.1f}" stroke="{color}"/>')
        body.append(text(x0 - 10, y + 4, f"{v:.1f}", t, anchor="end"))
    body.append(text(x0 - 10, y0 - 8, "rank IC", t, anchor="end"))
    for year in range(2022, 2026):
        mid = sx(date(year, 7, 1))
        body.append(text(mid, y1 + 22, str(year), t, anchor="middle"))
        if year > 2022:
            xt = sx(date(year, 1, 1))
            body.append(f'<line x1="{xt:.1f}" x2="{xt:.1f}" y1="{y1}" y2="{y1 + 5}" '
                        f'stroke="{t.axis}"/>')  # fmt: skip

    for name, color in (("Honest", t.s2), ("Leaky", t.s1)):
        s = ic[ic.model == name].sort_values("q")
        pts = [
            (sx(q.start_time.date() + (q.end_time.date() - q.start_time.date()) / 2), sy(v))
            for q, v in zip(s.q, s.ic, strict=True)
        ]
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        body.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2" '
                    'stroke-linejoin="round" stroke-linecap="round"/>')  # fmt: skip
        ex, ey = pts[-1]
        body.append(f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="4" fill="{color}" '
                    f'stroke="{t.surface}" stroke-width="2"/>')  # fmt: skip
        body.append(text(ex + 12, ey + 4, f"{name} model", t, size=13, ink=t.ink))
    leaky = ic[ic.model == "Leaky"].sort_values("q").ic.tolist()
    desc = (
        "Rank IC per quarter on the synthetic demo. The leaky fake model scores about "
        f"{sum(leaky[:9]) / 9:.2f} before the cutoff range and about {sum(leaky[-4:]) / 4:.2f} "
        "after it; the honest model stays near 0.15 throughout."
    )
    return frame(
        t,
        "CutoffDecay: the leaky model's edge disappears after its cutoff",
        "Rank IC by quarter, 4,000 synthetic headlines. The honest model reads only the text.",
        body,
        desc,
    )


# ------------------------------------------------------------------ figure 2


def signed(v: float) -> str:
    """+0.41 / −0.02, with a real minus sign."""
    return f"{v:+.2f}".replace("-", "\u2212")


def bar(x: float, w: float, y_base: float, y_end: float, color: str, r: float = 4) -> str:
    """A column with a rounded data end and a square baseline, up or down."""
    if abs(y_end - y_base) < 0.5:
        return ""
    r = min(r, abs(y_end - y_base), w / 2)
    if y_end < y_base:  # grows up
        d = (f"M{x:.1f},{y_base:.1f} V{y_end + r:.1f} Q{x:.1f},{y_end:.1f} {x + r:.1f},{y_end:.1f} "
             f"H{x + w - r:.1f} Q{x + w:.1f},{y_end:.1f} {x + w:.1f},{y_end + r:.1f} "
             f"V{y_base:.1f} Z")  # fmt: skip
    else:  # grows down
        d = (f"M{x:.1f},{y_base:.1f} V{y_end - r:.1f} Q{x:.1f},{y_end:.1f} {x + r:.1f},{y_end:.1f} "
             f"H{x + w - r:.1f} Q{x + w:.1f},{y_end:.1f} {x + w:.1f},{y_end - r:.1f} "
             f"V{y_base:.1f} Z")  # fmt: skip
    return f'<path d="{d}" fill="{color}"/>'


def mask_did(mask: dict[str, dict[str, float]], t: Theme) -> str:
    x0, x1, y0, y1 = 64, W - 32, 112, H - 72
    vals = [v for m in mask.values() for v in (m["pre"], m["post"])]
    vmin = min(0.0, min(vals)) - 0.05
    vmax = max(vals) + 0.08

    def sy(v: float) -> float:
        return y1 - (v - vmin) / (vmax - vmin) * (y1 - y0)

    body: list[str] = []
    # legend
    lx = 24
    for label, color in (("Δ before the cutoff", t.s1), ("Δ after the cutoff", t.s2)):
        body.append(f'<rect x="{lx}" y="74" width="10" height="10" rx="2" fill="{color}"/>')
        body.append(text(lx + 16, 83, label, t, size=12, ink=t.ink))
        lx += 160
    step = 0.1
    v = step * round(vmin / step + 0.4999)
    while v <= vmax:
        y = sy(v)
        color = t.axis if abs(v) < 1e-9 else t.grid
        body.append(f'<line x1="{x0}" x2="{x1}" y1="{y:.1f}" y2="{y:.1f}" stroke="{color}"/>')
        body.append(text(x0 - 10, y + 4, f"{v:+.1f}" if abs(v) > 1e-9 else "0", t, anchor="end"))
        v += step
    band = (x1 - x0) / len(mask)
    bw, gap = 24, 12  # the pair doesn't touch, so each bar's label has room
    for i, (name, m) in enumerate(mask.items()):
        cx = x0 + band * (i + 0.5)
        if max(abs(m["pre"]), abs(m["post"])) < 0.005:
            body.append(text(cx, sy(0) - 8, "no change on either side", t, anchor="middle"))
        else:
            for j, key in enumerate(("pre", "post")):
                color = t.s1 if key == "pre" else t.s2
                bx = cx - bw - gap / 2 + j * (bw + gap)
                body.append(bar(bx, bw, sy(0), sy(m[key]), color))
                ly = sy(m[key]) - 6 if m[key] >= 0 else sy(m[key]) + 15
                body.append(text(bx + bw / 2, ly, signed(m[key]), t, size=11, anchor="middle"))
        body.append(text(cx, y1 + 24, f"{name} model", t, size=13, ink=t.ink, anchor="middle"))
        body.append(
            text(cx, y1 + 42, "look-ahead ≈ " + signed(m["lookahead"]), t, size=12, anchor="middle")
        )
    desc = "; ".join(
        f"{n}: Δ before {m['pre']:+.2f}, Δ after {m['post']:+.2f}, look-ahead {m['lookahead']:+.2f}"
        for n, m in mask.items()
    )
    return frame(
        t,
        "Mask: what hiding company names costs, before vs after the cutoff",
        "Δ = IC(original) − IC(names masked). Look-ahead ≈ Δ before − Δ after.",
        body,
        desc,
    )


def main() -> None:
    ic, mask, cutoff = demo_data()
    OUT.mkdir(parents=True, exist_ok=True)
    for t in (LIGHT, DARK):
        (OUT / f"cutoff-decay-{t.name}.svg").write_text(cutoff_decay(ic, cutoff, t), "utf-8")
        (OUT / f"mask-did-{t.name}.svg").write_text(mask_did(mask, t), "utf-8")
    for n, m in mask.items():
        print(
            f"{n:<11} Δ_pre {m['pre']:+.3f}  Δ_post {m['post']:+.3f}  "
            f"look-ahead {m['lookahead']:+.3f}"
        )
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
