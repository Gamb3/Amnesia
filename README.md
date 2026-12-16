<p align="center">
  <img src="Logo.jpeg" alt="AMNESIA" width="480">
</p>

<p align="center">
  <a href="https://github.com/Gamb3/Amnesia/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Gamb3/Amnesia/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-blue">
  <img alt="MIT license" src="https://img.shields.io/badge/license-MIT-green">
  <img alt="Status: alpha" src="https://img.shields.io/badge/status-alpha-orange">
</p>

# amnesia

**pytest for LLM backtests.** Point it at your prediction function and your dataset. It runs independent leakage probes and tells you how much of your backtest "edge" is the model remembering the future.

```
pip install llm-amnesia        # import amnesia
```

> Status: v0.1 (alpha). Two of the five planned probes ship; the API may change. MIT licensed.

## Why

An LLM trained on text up to 2024 has read the news *after* the headlines in your 2023 backtest. Ask it to score "Acme beats estimates" and it may already know how Acme's stock moved next. Two separate effects can creep into an LLM backtest:

- **Look-ahead bias.** The model recalls the actual outcome, which inflates backtest performance.
- **Distraction.** The model's general opinion of a well-known company interferes with reading the text. It can push performance either way.

Published estimates of how much this matters range from modest to large. Look-ahead depends on the model, the prompt and the data, so it has to be measured **for each pipeline**. amnesia makes that a one-liner.

## Quickstart

```python
from amnesia import Audit, Pricing, probes
from amnesia.predictors import OpenAICompatible

predict = OpenAICompatible("https://api.deepseek.com/v1", "deepseek-chat",
                           prompt="Sentiment of this headline, -1 to 1, number only: {text}",
                           api_key_env="DEEPSEEK_API_KEY", max_tokens=8)
audit = Audit(predict, data="headlines.csv", model_cutoff=("2024-06-01", "2024-12-31"),
              pricing=Pricing(input_per_mtok=0.27, output_per_mtok=1.10))
print(audit.estimate())                     # calls, tokens and worst-case $ before spending
report = audit.run([probes.CutoffDecay(), probes.Mask()], budget_usd=5.0)
report.to_markdown("audit.md")
```

`predict` can be any function `text -> float` or `(text, date) -> float`, any object with a `.predict` method, or one of the bundled adapters: `OpenAICompatible` (OpenAI, DeepSeek, vLLM, LM Studio, Ollama's `/v1`, …) and `Ollama`.

Your data needs one row per scored text:

| column | type | |
|---|---|---|
| `id` | str | unique |
| `text` | str | headline, paragraph, transcript chunk |
| `date` | date | publication date |
| `entity` | str | company name |
| `outcome` | float | what actually happened next (e.g. next-day return) |
| `ticker` | str, optional | masked too |
| `aliases` | list[str], optional | brands, CEO, HQ city: anything else that identifies the company |

### Try it without an API key

```
amnesia demo
```

This generates synthetic headlines about invented companies and audits two fake models: one that secretly remembers outcomes before its cutoff, and one that only reads the text. It runs offline in a few seconds:

```
┌─ amnesia — fake leaky model · sentiment → next-day return (n=4,000) ──────────────────────────┐
│ CutoffDecay  IC 0.570 → 0.084 after cutoff, decay +0.486 [+0.419, +0.555]         ⚠ HIGH      │
│ Mask         Δ_pre +0.407 · Δ_post -0.018 · look-ahead ≈ +0.425 [+0.368, +0.485]  ⚠ HIGH      │
│                                                                                               │
│ Verdict: CutoffDecay and Mask agree: the in-sample edge is overstated because the model       │
│ appears to remember the future. Trust post-cutoff results only.                               │
└───────────────────────────────────────────────────────────────────────────────────────────────┘
```

The honest model comes out `✓ OK` on both probes. `amnesia demo --model all` adds a third fake that is distracted by company names but doesn't recall outcomes.

### From the command line

```
amnesia estimate audit.yaml          # no calls, just the count and the worst-case cost
amnesia run audit.yaml --budget 5    # asks before spending; --yes to skip the prompt
```

See [examples/audit.yaml](examples/audit.yaml) for a config that audits a local Ollama model.

### Real data

```
uv sync --extra data
amnesia data gkg examples/gdelt/universe.csv --start 2025-01-01 --out .amnesia/data/headlines.csv
```

This builds a dataset of company headlines from [GDELT](https://www.gdeltproject.org/)'s bulk files, with next-day excess returns from yfinance. Every day is read the same way, with fixed noise filters. The build resumes if it is interrupted, and prices are never committed. See [examples/gdelt](examples/gdelt/README.md).

> **Ollama tip:** keep `num_ctx` small (the adapter defaults to 2048). Scoring prompts are short, and a large context can push model layers off the GPU. In one test, a 35B model went from about 4 s per call to 0.26 s.

## How it works

Every probe runs in two phases. In `plan` it lists the texts it needs scored, without calling the model. In `analyze` it computes its result from the predictions. Between the phases, amnesia merges all the probes' requests, skips anything already cached, and checks the cost against your budget **before** the first call. So `estimate()` is exact, a text that two probes need is paid for once, and a run never stops halfway because it ran out of money.

```mermaid
flowchart TB
    data[("Your data<br/>id · text · date · entity · outcome")] --> plan

    subgraph plan ["1 · plan: each probe lists the texts it needs scored (no model calls)"]
        direction LR
        cd["CutoffDecay"] ~~~ mk["Mask"]
    end

    plan --> run

    subgraph run ["between the phases: score only what isn't cached, within budget"]
        direction LR
        dedup["Merge &<br/>deduplicate"] --> cache{"Cached?"}
        cache -- "no" --> budget["Estimate cost<br/>check budget"] --> exec["Executor<br/>threads · rate limit"]
        exec --> model[["Your model"]] --> store[("SQLite cache")] --> preds["Predictions"]
        cache -- "yes" --> preds
    end

    run --> analyze

    subgraph analyze ["2 · analyze: each probe turns predictions into a finding"]
        direction LR
        f1["CutoffDecay finding"] ~~~ f2["Mask finding"]
    end

    analyze --> verdict{{"Verdict"}} --> out["Markdown · JSON · console"]
```

## What the probes measure

| Probe | Question | Status |
|---|---|---|
| `CutoffDecay` | Does the signal get worse once the model can no longer know the outcome? | v0.1 |
| `Mask` | Does anonymising the text cost more performance before the cutoff than after? | v0.1 |
| `Recall` | Asked directly, does the model know what happened next? | planned (v0.2) |
| `Propensity` | Does accuracy rise with how *familiar* the model finds the text (the LAP test)? | planned (v0.2) |
| `Transplant` | Same text with a peer company's name: does the forecast follow the peer's actual outcome? | planned (v0.3) |

**CutoffDecay** compares the metric (rank IC by default) on items published before the model's training cutoff with items published after it. Training cutoffs are fuzzy, so you give a *range*; items inside it are left out of the headline comparison, and a sweep over candidate cutoffs is reported alongside. If the post-cutoff sample is too small to detect a decay as large as the whole pre-cutoff edge, the probe says **INCONCLUSIVE** rather than "OK". Decay alone is not proof of leakage, because ordinary alpha decay looks the same. That is what the next probe is for.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/cutoff-decay-dark.svg">
  <img alt="Line chart of rank IC by quarter on the synthetic demo. The leaky fake model scores about 0.55 before the cutoff range and about 0.1 after it; the honest model stays near 0.15 throughout." src="docs/img/cutoff-decay-light.svg" width="760">
</picture>

**Mask** re-scores every text three more times, each time hiding more (`Widget` is listed as one of Acme's aliases):

| level | what the model sees |
|---|---|
| original | Acme Corp (NYSE: ACME) beats estimates on March 12, 2024 as Widget sales jump 20% |
| `entities` | Company X beats estimates on March 12, 2024 as Company X sales jump 20% |
| `+ dates` | Company X beats estimates on [DATE] as Company X sales jump 20% |
| `+ numbers` | Company X beats estimates on [DATE] as Company X sales jump [NUM] |

For each level it reports Δ = metric(original) − metric(masked), plus **coverage** (the share of items where the level actually replaced something). Masking removes two things at once:

- the model's ability to **recall** the outcome, which can only help *before* the cutoff;
- the model's **opinions** about a recognisable company (distraction), which act on *both* sides.

So the difference-in-differences **look-ahead ≈ Δ_pre − Δ_post** isolates recall, and Δ_post estimates distraction. The same subtraction cancels the legitimate signal that masking destroys (the "20 %" in "revenue up 20 %"), provided it is destroyed equally on both sides of the cutoff.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/mask-did-dark.svg">
  <img alt="Column chart of the Mask probe on the synthetic demo. Masking names changes nothing for the honest model. For the distracted model, Δ is −0.01 before and −0.02 after the cutoff, a look-ahead of +0.01. For the leaky model, Δ is +0.41 before and −0.02 after, a look-ahead of +0.43." src="docs/img/mask-did-light.svg" width="760">
</picture>

The charts come from the offline demo (`amnesia demo --model all`); `uv run python scripts/make_figures.py` redraws them.

All estimates come with bootstrap 95 % confidence intervals. Items published on the same day share a market shock, so resampling is by date, not by item, whenever there are enough dates.

### Reading the verdict

- **HIGH / MEDIUM.** Evidence of look-ahead. When both probes agree, trust post-cutoff performance only.
- **Decay but no masking signature.** The verdict says so explicitly. This can be alpha decay, a regime change, or leakage through cues the masking missed (check coverage).
- **OK.** Nothing detected *at this sample size*. The report prints the smallest effect the sample could have detected. Absence of evidence is not proof.
- **INCONCLUSIVE.** Not enough data to tell. Usually the fix is more post-cutoff items.

With 95 % intervals, an honest model will still be flagged by chance about once in 40 audits. Treat a borderline result as a reason to collect more post-cutoff data, not as a conviction.

## Cost safety

- `estimate()` counts the exact calls needed (requests shared between probes are deduplicated) and prices them from *your* $/M-token figures. amnesia ships no price table, because prices go stale.
- Every prediction is cached in SQLite (`.amnesia/cache.sqlite`), keyed by model fingerprint, prompt, text, date and repeat index. Re-running never pays twice, and a run stopped by the budget resumes where it left off. A bare Python function is cached to disk only if you give it a `cache_id`, so editing the function never serves stale predictions.
- `budget_usd` is a hard stop. Each call reserves its estimated worst-case cost before it is sent. If a backend reports more tokens than estimated, later reservations scale up to match.
- Adapters use temperature 0 and a small `max_tokens`, and they warn loudly if the model emits reasoning tokens, which can multiply output cost 50–100×.
- `n_repeats` re-queries nondeterministic models and reports the within-item spread.

## Prior art

amnesia builds on this work rather than replacing it. Each paper offers one method, and each tool covers one layer. amnesia aims to run them all against *your* pipeline and return one verdict.

| Work | What it contributes |
|---|---|
| Glasserman & Lin (2023), [Assessing Look-Ahead Bias in Stock Return Predictions Generated by GPT Sentiment Analysis](https://arxiv.org/abs/2309.17322) | The anonymisation method behind `Mask`; found distraction exceeded look-ahead in-sample |
| Gao, Jiang & Yan (2025), [Detecting Lookahead Bias in LLM Forecasts](https://arxiv.org/abs/2512.23847) | The Lookahead Propensity (LAP) test, planned as `Propensity` |
| Benhenda (2026), [Look-Ahead-Bench](https://arxiv.org/abs/2601.13770) ([code](https://github.com/benstaf/lookaheadbench)) | A benchmark comparing models, with an alpha-decay metric |
| He, Lv, Manela & Wu (2025), [Chronologically Consistent Large Language Models](https://arxiv.org/abs/2502.21206) | ChronoBERT / ChronoGPT: open point-in-time models |
| Yan, Tang, Gao, Jiang & Lu (2026), [DatedGPT](https://arxiv.org/abs/2603.11838) | A yearly series of point-in-time models |
| Engelberg, He, Lv, Manela & Mullins (2026), [Lookahead Bias in Large Language Models: Measurement and Mitigation](https://arxiv.org/abs/2612.05165) | Survey of measurement and mitigation |
| [`entity-neutering`](https://pypi.org/project/entity-neutering/) | Text anonymisation for this purpose; planned as an optional backend for `Mask` |
| [`traceguard`](https://pypi.org/project/traceguard/) | Point-in-time instrumentation for LLM pipelines (adjacent, not competing) |

If you have a point-in-time model trained only on text before your sample starts, it is the strongest control available. amnesia is for the much more common case where you don't.

## Limitations

- **Masking is never perfect.** A product, a CEO, a city or a distinctive number can still identify a company. List them in `aliases`, and read the coverage numbers. v0.1 masks names it is given plus regex patterns for tickers, dates and numbers; it does not yet detect *other* companies or people mentioned in the text (NER is planned).
- **Cutoffs are fuzzy and often undisclosed.** Give a range, and expect results to depend on it; the cutoff sweep shows how much.
- **Small post-cutoff samples prove little.** That is often the binding constraint for a recently released model. amnesia reports what it could have detected instead of declaring a pass.
- **The difference-in-differences assumes distraction is the same before and after the cutoff.** That holds in expectation, but with few companies their period-specific returns can make it differ. Confidence intervals resample dates, not companies, so with a handful of names they are too narrow. Use many names.
- **The metric is pooled.** v0.1 computes one Spearman IC over all items. Per-date cross-sectional IC and long-short Sharpe are planned for v0.2.
- **The fake models are a test fixture, not evidence about real ones.** They prove the probes detect what they are designed to detect. How large these effects are in real LLMs is an empirical question, and running amnesia on a real model is how you answer it.

## Roadmap

- **v0.2.** A real-data example (GDELT headlines + yfinance; builder done, and a first audit of a local Qwen4 model came back INCONCLUSIVE for lack of post-cutoff data); `Recall`; `Propensity` (LAP, with a local log-prob scorer); HTML report; per-date IC and long-short Sharpe; optional `entity-neutering` and spaCy NER masking.
- **v0.3.** `Transplant` (peer-map input), a GitHub Action, and an "audited by amnesia" badge.
- **v1.0.** A public leaderboard of popular models on a standard task.

## Development

```
uv sync
uv run pytest              # offline; includes the leaky-vs-honest end-to-end tests
uv run pytest -m "not slow"
uv run ruff check . && uv run mypy
```

Tests never touch the network: HTTP adapters run against `httpx.MockTransport`, and a fixture fails any test that opens a socket. See [PLAN.md](PLAN.md) for the design.
