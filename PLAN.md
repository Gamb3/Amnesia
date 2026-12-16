# PLAN — `amnesia` v0.1

Written from the project brief (kept outside the repo). This plan covers v0.1 in detail and v0.2+ only where it shapes v0.1 interfaces.

Hard rule for every milestone: **no paid API calls, no network in tests or CI.** HTTP adapters are tested with `httpx.MockTransport` only.

---

## 1. Architecture in one picture

```mermaid
flowchart TB
    data[("data.py · Dataset")] --> plan

    subgraph plan ["probes/*.plan() → PredictionRequest list"]
        direction LR
        cd["CutoffDecay"] ~~~ mk["Mask<br/>(masking.py)"]
    end

    plan --> run

    subgraph run ["audit.py: execute"]
        direction LR
        dedup["merge &<br/>deduplicate"] --> cache{"cache.py<br/>cached?"}
        cache -- "no" --> budget["cost.py<br/>estimate · BudgetGuard"] --> exec["executor<br/>thread pool · RateLimiter"]
        exec --> model[["predictors/<br/>callable · OpenAICompatible<br/>Ollama · fakes"]] --> store[("cache.py<br/>SQLite write")] --> preds["Predictions"]
        cache -- "yes" --> preds
    end

    run --> analyze

    subgraph analyze ["probes/*.analyze() → Finding"]
        direction LR
        f1["CutoffDecay"] ~~~ f2["Mask"]
    end

    analyze --> report{{"report.py · AuditReport · verdict"}} --> out["markdown · JSON · rich console"]
```

**The central design decision: probes run in two phases.**

1. `plan(dataset, ctx) -> list[PredictionRequest]` — declare every (text, date) the probe needs scored. No model calls.
2. `analyze(dataset, results, ctx) -> Finding` — compute metrics from the returned predictions.

Why this matters:
- `estimate()` is **exact**, not a guess: it counts the real uncached requests across all probes.
- Requests are **deduplicated across probes**: `CutoffDecay` and `Mask` both need the original text scored; it's paid once.
- The budget guard sees the whole job up front and can refuse to start, instead of failing halfway.
- Probes become pure functions of (dataset, predictions) → trivial to unit-test without any model.

---

## 2. Module-by-module design

### `data.py`
- `Item` (pydantic v2, frozen): `id: str`, `text: str`, `date: date`, `entity: str`, `ticker: str | None`, `aliases: tuple[str, ...] = ()`, `outcome: float`.
- `Dataset`: immutable wrapper around `list[Item]` with cached numpy views (`outcomes`, `dates`) and `split(cutoff_start, cutoff_end) -> (pre, ambiguous, post)`.
- `load_dataset(src)` accepts `DataFrame | Sequence[Item] | path (.csv / .jsonl)`.
- Validation (errors collected and reported together, not one at a time): unique `id`, parseable dates, finite `outcome`, non-empty `text`/`entity`; `aliases` from CSV accepted as JSON list or `;`-separated string. Warnings (not errors): entity never appears in its own text (masking will do nothing for that row), duplicate texts.

### `predictors/`
- `base.py` — `Predictor` protocol: `predict(text: str, date: date | None = None) -> float`. Optional `fingerprint() -> str` (model id + prompt hash + params) used as the cache key; optional `usage` reporting for real token counts.
- `as_predictor(obj, cache_id=None)` wraps bare callables. **A bare callable is only persistently cached if the user gives `cache_id`** — otherwise editing your function would silently serve stale predictions. Without it: in-memory cache only, with a one-line notice.
- `openai_compat.py` — `OpenAICompatible(base_url, model, prompt, parser, api_key_env=..., max_tokens=16, temperature=0, timeout, retries)`. Sync `httpx.Client`. Retries with backoff on 429/5xx. **Reasoning detection:** warns loudly (once) if `usage.completion_tokens_details.reasoning_tokens > 0`, the message has `reasoning_content`, or content contains `<think>`. API key read from an env var, never from config files.
- `ollama.py` — `Ollama(model, prompt, parser, host="http://localhost:11434")` via `/api/generate` with `options.temperature=0`, `num_predict`.
- `parsers.py` — `number` (first float in the output, optional clip), `label` (`positive/neutral/negative` → `1/0/-1`, configurable map), `regex:<pattern>`. A parse failure → `NaN` + counted in the report, never a crash.
- `fakes.py` — see §4.

### `masking.py`
Cumulative levels: `entities` → `+dates` → `+numbers`.

| Level | What gets replaced | Placeholder (configurable) |
|---|---|---|
| `entities` | `entity`, each alias, the item's `ticker` (bare, `$TICK`, `(NASDAQ: TICK)`), case-insensitive, word-bounded, possessives kept (`Apple's` → `Company X's`) | `Company X` |
| `+dates` | ISO dates, `Month D, YYYY`, `D Month YYYY`, `Q3 2024` / `3Q24`, `fiscal 2024`, `FY24`, bare years 1990–2039, month names | `[DATE]` |
| `+numbers` | numbers with `%`, `$`, `€`, decimals, thousands separators, `million/billion/bn/m` suffixes | `[NUM]` |

- Replacement order matters: longest alias first; dates before numbers (years are numbers).
- `mask(item, level) -> MaskResult(text, n_replacements_by_kind)`.
- **Coverage** per level = share of items where that level's maskers replaced ≥ 1 span. Also reported: share of items where the entity itself was found. Low entity coverage is surfaced as a warning ("masking can't remove what it can't find").
- Masked levels that include `dates` also call the predictor with `date=None` — passing the date as a parameter would undo the masking.
- `[ner]` extra: a `NerMasker` hook (spaCy `ORG/PERSON/GPE`) is stubbed in v0.1 with a clear TODO; the regex/alias path is the default.

### `metrics.py`
- `Metric` protocol: `name`, `higher_is_better`, `__call__(pred: ndarray, outcome: ndarray) -> float`.
- v0.1 ships `SpearmanIC` (default) and `HitRate` (sign agreement — cheap and intuitive, worth having from day one). Long-short return and Sharpe are v0.2.
- `bootstrap(...)` — percentile CIs, seeded `numpy.random.Generator`, vectorised (rank the resample matrix row-wise, then a row-wise Pearson), `n_boot=2000` default. Three shapes:
  - `ci(metric, pred, y)` — one group.
  - `ci_diff(metric, group_a, group_b)` — independent resamples (pre vs post).
  - `ci_paired_diff(metric, pred_a, pred_b, y)` — same resampled indices for both (original vs masked).
- **Cluster bootstrap by date** (resample whole dates, not items) is the default when there are ≥ 30 distinct dates. News items on the same day share a market shock; item-level resampling would understate CI width. Falls back to item-level with a note.
- `min_detectable_ic_diff(n_a, n_b)` — Fisher-z approximation of the minimum detectable difference at 80 % power, α = 0.05. This is what lets the report say "post-cutoff sample can only detect differences > 0.09".

### `cache.py`
- SQLite, one table: `key TEXT PRIMARY KEY, value REAL, raw TEXT, tokens_in INT, tokens_out INT, created_at`.
- `key = sha256(json([fingerprint, text, date_or_null, repeat_index, params]))`. **`repeat_index` is part of the key** so `n_repeats=5` gets 5 real calls, not one cached call 5 times.
- Thread-safe: one connection, `check_same_thread=False`, guarded by a lock; WAL mode.
- Default path: `./.amnesia/cache.sqlite` (project-local, easy to delete, easy to gitignore). Override via `Audit(cache=...)` or `cache=None` to disable.

### `cost.py`
- `estimate(requests, predictor, pricing) -> CostEstimate(calls_total, calls_cached, calls_to_make, tokens_in, tokens_out, usd)`.
- Tokens in ≈ `len(prompt_rendered) / 4`, or `tiktoken` if the `[tokens]` extra is installed. Tokens out = `max_tokens` (an upper bound, labelled as such).
- `Pricing(input_per_mtok, output_per_mtok)` from config; no built-in price table (prices go stale, and a wrong default is worse than none). Fakes and Ollama cost $0.
- `BudgetGuard(budget_usd)` — **reserves** each call's estimated worst-case cost (input tokens × 1.25 + `max_tokens`) before sending it, then settles to the actual usage the response reports. If a call costs more than it reserved, later reservations scale up by the worst observed ratio, and in-flight calls are capped at `concurrency` while a budget is set. The cap holds whenever reservations are upper bounds; an underestimate can overshoot only by the calls already in flight. On breach: stop dispatching, let in-flight calls finish (they are cached), raise `BudgetExceeded` with a "re-run to resume" message.

### `audit.py`
```python
audit = Audit(predict=..., data=df, model_cutoff=("2024-06-01", "2024-12-31"),
              metric="ic", cache=".amnesia/cache.sqlite", pricing=None,
              n_repeats=1, concurrency=8, rate_limit_per_s=None, seed=0)
audit.estimate(probes=None)     # default probes if None
audit.run(probes, budget_usd=None) -> AuditReport
```
- `model_cutoff` accepts a single date or a `(start, end)` range. A single date is treated as a zero-width range, with a report note that cutoffs are fuzzy.
- Executor: `ThreadPoolExecutor` + token-bucket rate limiter + `rich` progress bar. Threads, not asyncio, because user predictors are plain sync callables; v0.2 can add an optional `apredict` path.
- Repeats: predictions are averaged per item for the metrics; the mean within-item std is reported as a nondeterminism stat.

### `probes/`
- `base.py` — `Probe` ABC (`name`, `plan`, `analyze`), `PredictionRequest(item_id, text, date, tag)`, `ProbeContext(cutoff, metric, seed, n_boot)`.
- `cutoff_decay.py` — `CutoffDecay(grid_points=9, min_post_n=200)`:
  - Headline: metric on **pre** (date < range start) vs **post** (date > range end); the ambiguous window is excluded and its size reported.
  - Curve: for each candidate cutoff across the range (plus a margin either side), metric before vs after → table in the report (a figure comes with the HTML report in v0.2).
  - Severity from decay = metric_pre − metric_post and its CI (thresholds in §5). `INCONCLUSIVE` if `n_post < min_post_n` or the CI is wider than the effect being tested.
  - Interpretation states the caveat plainly: **decay alone can also be ordinary alpha decay or a regime change** — that is why `Mask` exists.
- `mask.py` — `Mask(levels=("entities", "dates", "numbers"))`:
  - Δ_level = metric(original) − metric(masked), paired bootstrap, per level, overall and pre/post.
  - **Look-ahead estimate per level = Δ_pre − Δ_post** (difference-in-differences), CI via independent resamples of pre and post with pairing inside each group. Distraction estimate ≈ Δ_post (the part that exists on both sides).
  - Why DiD helps with `+numbers`: masking numbers also destroys legitimate signal ("revenue up 20 %"), so Δ_post is large there — but that destruction happens on both sides and cancels.
  - Headline number: the look-ahead estimate at the strongest level, with coverage next to it.
  - Without a `model_cutoff`, reports Δ only and says the look-ahead/distraction split is unavailable.
- `recall.py`, `propensity.py`, `transplant.py` — classes exist, documented, `plan()` raises `NotImplementedError("planned for v0.2 — see PLAN.md")`.

### `report.py`
- `Severity`: `OK < LOW < MEDIUM < HIGH`, plus `INCONCLUSIVE` (never collapsed into OK — "we couldn't tell" ≠ "clean").
- `Finding` (pydantic): `probe`, `headline`, `metrics: dict[str, Estimate]` where `Estimate = (value, ci_low, ci_high, n)`, `severity`, `interpretation`, `warnings`, `tables` (e.g. the cutoff curve, per-level Δ).
- `AuditReport`: run metadata (amnesia version, predictor fingerprint, dataset hash and size, cutoff, metric, seed, n_boot, call/cost stats, nondeterminism stat), `findings`, `verdict`.
- Verdict rules: any `HIGH` → "in-sample edge is overstated; trust post-cutoff results only"; all `OK` with adequate power → "no leakage detected at this sample size" (never "no leakage"); any `INCONCLUSIVE` among the rest → says which probe lacked power and how many more post-cutoff items would help.
- Renderers: `to_markdown(path=None)`, `to_json(path=None)`, `__rich__` for the CLI. HTML is v0.2.

### `synthetic.py`
`make_demo_dataset(n_items=3000, n_companies=40, start="2022-01-01", end="2025-12-31", cutoff=("2024-06-01","2024-12-31"), seed=0) -> DataFrame`
- Invented company names from syllables (no real tickers), each with aliases (CEO name, flagship product, HQ city) and a 3–4 letter fake ticker.
- Headlines from ~30 templates with planted sentiment drawn from a fixed lexicon, plus dates ("in Q3 2023", "on March 4, 2024") and numbers ("rose 12%") so every masking level has something to bite on. Some headlines mention only an alias, not the entity (to exercise coverage warnings).
- `outcome = β·sentiment + γ·company_drift + ε`. The planted signal is stationary across the cutoff, so an honest model shows **no** decay by construction.

### `cli.py` (typer)
- `amnesia demo [--n 3000] [--seed 0] [--model leaky|honest|distracted|all]` — synthetic data + fakes, offline, prints the rich report; default runs leaky and honest side by side.
- `amnesia estimate config.yaml`
- `amnesia run config.yaml [--budget 5] [--yes]` — shows the estimate and asks for confirmation when the cost is > $0 (`--yes` skips the prompt).
- Config schema validated with pydantic:
```yaml
data: headlines.csv
model_cutoff: ["2024-06-01", "2024-12-31"]
metric: ic
predictor:
  kind: openai_compatible      # | ollama | python
  base_url: https://api.deepseek.com/v1
  model: deepseek-chat
  api_key_env: DEEPSEEK_API_KEY
  prompt_file: prompt.txt      # {text} and optional {date} placeholders
  parser: number
  max_tokens: 8
  # kind: python → callable: "my_pkg.signals:score", cache_id: "my-signal-v3"
pricing: {input_per_mtok: 0.27, output_per_mtok: 1.10}
probes: [cutoff_decay, mask]
run: {n_repeats: 1, concurrency: 8, rate_limit_per_s: 5, seed: 0}
output: {markdown: audit.md, json: audit.json}
```

---

## 3. Severity thresholds (v0.1 defaults, all overridable)

| Probe | HIGH | MEDIUM | LOW / OK |
|---|---|---|---|
| CutoffDecay | decay CI excludes 0 **and** decay ≥ 50 % of IC_pre | decay CI excludes 0 | CI includes 0 and power adequate |
| Mask (DiD) | look-ahead CI excludes 0 **and** ≥ 0.02 IC | CI excludes 0 | CI includes 0 and power adequate |

These are judgment calls; the README will say so, and every report prints the raw numbers next to the label.

---

## 4. The fakes and the key test

All three are deterministic (hash-seeded noise), so the test is not flaky.

| Fake | Reads the text | Reacts to names (distraction) | Recalls outcomes pre-cutoff (look-ahead) |
|---|---|---|---|
| `FakeHonestModel` | lexicon sentiment | no | no |
| `FakeDistractedModel` | lexicon sentiment | adds a per-company bias when the name/alias is in the text | no |
| `FakeLeakyModel` | lexicon sentiment | yes | yes: memorises `(entity, date) → outcome` for pre-cutoff items; recall fires only when it can identify the company (name or alias in text) **and** knows the date (parameter or date in text) |

The recall rule is the point: it makes the fake behave like the real failure mode. Masking entities kills recall but not sentiment; an unmasked alias lets recall leak through, which exercises the coverage warning.

`tests/test_end_to_end.py` (the most important test in the repo):
1. Leaky → `CutoffDecay` is `HIGH`, `Mask` look-ahead CI excludes 0 and is positive, verdict says "overstated".
2. Honest → no probe above `LOW`, look-ahead CI includes 0.
3. Distracted → Δ_pre and Δ_post both clearly non-zero, but look-ahead CI includes 0, so the probes tell distraction apart from look-ahead.
4. Same three checks repeated over 3 seeds (marked `slow`, still offline, still < 30 s).

---

## 5. Milestones

Each milestone ends with ruff + mypy clean and its tests green.

| # | Milestone | Done when |
|---|---|---|
| M1 | Repo skeleton: `uv init`, pyproject (hatchling, src layout, extras, entry point), ruff/mypy/pytest config, pre-commit, CI workflow, LICENSE, `.gitignore`, `git init` | `uv run pytest` runs (0 tests), `uv run amnesia --help` works |
| M2 | `data.py`, `synthetic.py` | validation tests; generator reproducible by seed |
| M3 | `metrics.py` with the bootstrap variants and the power helper | tests against scipy on known inputs; CI coverage sanity check on simulated data |
| M4 | `masking.py` | table-driven tests per level, incl. possessives, `$TICK`, `(NYSE: X)`, `Q3 2024`, `FY24`, overlap/ordering cases |
| M5 | `predictors/` (protocol, parsers, fakes, OpenAI-compatible, Ollama) | adapters tested with `httpx.MockTransport`: success, 429 retry, parse failure → NaN, reasoning-token warning |
| M6 | `cache.py`, `cost.py`, `audit.py` executor | cache hit on rerun = 0 calls; budget never exceeded under concurrency; dedup across probes |
| M7 | `CutoffDecay`, `Mask`, v0.2/v0.3 stubs | probe unit tests on hand-built predictions |
| M8 | `report.py` + `cli.py` | snapshot tests of markdown/JSON; `amnesia demo` < 30 s |
| M9 | End-to-end leaky / honest / distracted test | §4 passes |
| M10 | README, `examples/quickstart.py`, citations checked against arXiv | definition of done in the brief §8 met |

---

## 6. Things I'll decide unless you object

- Threads (not asyncio) for concurrency in v0.1.
- Cache at `./.amnesia/cache.sqlite`; a bare callable is persistently cached only with an explicit `cache_id`.
- No built-in price table; prices must come from config.
- Cluster bootstrap by date as the default CI method.
- `HitRate` ships in v0.1 alongside Spearman IC (it costs nothing extra).
- A third fake, `FakeDistractedModel`, beyond the brief's two.
- `INCONCLUSIVE` is its own severity and is never shown as a pass.
- The README states that masking is never perfect and that decay can have causes other than leakage.
- Before the README cites them, I'll check that each arXiv ID in the prior-art table resolves to the paper named. (Done: all six resolve, and titles and authors match.)

## 7. Status (2026-12-15)

v0.1 scaffold done: M1–M10 complete in one pass. 119 tests (offline, 93 % coverage), `ruff` and `mypy --strict` clean, `amnesia demo` ≈ 7 s.

Changes from the plan above, found while building:
- **Cross-probe verdict.** If CutoffDecay flags but Mask finds no look-ahead, the verdict is MEDIUM and says the decay may be alpha decay, a regime change, or leakage the masking missed. On synthetic seed 0 the honest model shows a ~2σ chance decay, which is why this case needs its own wording.
- **Adaptive budget guard** (see `cost.py` above): a test showed that a backend reporting more tokens than the chars/4 estimate could overshoot a fixed reservation.
- **Synthetic data uses 100 companies.** With 40, the distraction effect depended on which companies happened to do well in each period, so Δ_pre ≠ Δ_post even with no look-ahead. The README lists this under limitations (CIs resample dates, not companies).
- **The distracted fake's opinion is mostly arbitrary** (it hurts on balance, as in Glasserman & Lin), with stronger weight so it is visible.
- **Aliases accept Python list reprs**, because `DataFrame.to_csv` writes lists that way.
- **ruff excludes `*.md`**, because it reformatted a code block in a markdown file.
- The demo uses n = 4000 and 1000 bootstrap resamples (library default 2000).

### v0.2 in progress: real-data example (2026-12-15)

- **Dataset: GDELT** headlines, January 2025 to now, 80 US large caps. Chosen because Qwen4-35B-A3B (released 2026-12-04, cutoff undisclosed) needs data from both sides of a recent cutoff. FNSPID ends in 2023, and the other Hugging Face candidates are gated, too small, or changed collection mid-way. Terms: unrestricted use with a citation.
- **Source: bulk GKG 2.1 files, not the DOC 2.0 API.** The API returned 429s far beyond its documented one-request-per-5-seconds limit; a background build fetched 0 windows in 7 minutes. The bulk files have no rate limit. Each is about 5 MB zipped, with 1,000–1,500 English articles, and every row has a page title. The builder reads 4 files a day (00/06/12/18 UTC, the next file in the hour if one is missing), about 2,800 files in all. Only the matching titles are cached, per file and keyed by the universe. The DOC API builder (`amnesia data gdelt`, `sort=hybridrel`) is kept as an alternative.
- **Collection is identical every day:** the same slots and the same title matching (name or `match` aliases, as written or in capitals; `exclude` phrases removed). The same noise filters apply every day: holdings notices, analyst attribution (dropped for the bank only), shopping, and viewing guides. Repeats are removed, then up to 8 headlines per company per month are kept, chosen by stable hash.
- **Outcome:** the return from the first close *after* the headline was seen to the next close, minus SPY. Prices come from yfinance (`[data]` extra) at runtime and are never committed.
- **Prices:** today's yfinance row is a live price until the session closes, so it is dropped, and downloads that reach today are not cached.
- **Ollama:** `num_ctx` (default 2048). At Ollama's default 131k context, Qwen4 ran 64 % on CPU at ~4 s/call; at 1024 it ran fully on GPU at ~0.26 s/call.
- **Masking fix found with real tickers:** names are now masked before bare tickers ("AT&T" no longer becomes "AT&Company X"), and bare tickers shorter than 3 characters aren't masked ("Series C").

## 8. Facts checked while planning

- `amnesia` on PyPI is an unrelated WSGI reloader (v0.2.0). **`amnesia-audit` is free.**
- `entity-neutering` 0.1.0 (MIT) depends on `openai`, `gensim`, `plotly`, `seaborn`, `statsmodels`, `nltk`, `scikit-learn`, `lxml` and more. That is far heavier than our whole runtime, and its `openai` dependency suggests it may make LLM calls itself.
- `traceguard` 1.6.0 has a `contamination-hf` extra (torch + transformers). It is adjacent to our `Propensity` probe; worth reading before v0.2 to avoid duplicating it.
- Local tooling: uv 0.13.5; Python 3.11, 3.13 and 3.14 installed; Ollama client installed but no server running (not needed for v0.1).

## 9. Decisions (answered 2026-12-15)

1. **Distribution name: `llm-amnesia`** (free on PyPI); import name `amnesia`; repo `amnesia`.
2. **License:** MIT.
3. **Default metric:** Spearman IC. HitRate also ships in v0.1; long-short Sharpe in v0.2.
4. **CLI config:** YAML.
5. **Masking:** fully in-house for v0.1; `entity-neutering` becomes an optional `[neuter]` extra in v0.2.
6. **GitHub repo:** https://github.com/Gamb3/Amnesia (private); work is committed and pushed there.
7. **IC mode:** pooled Spearman with date-clustered bootstrap in v0.1; per-date cross-sectional IC in v0.2.
8. **Git:** local repo with one commit per milestone; no remote, no push.
