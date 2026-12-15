# Real-data example: GDELT headlines

Audits a local model on news headlines about 80 large US companies, January 2025 onward.

```
uv sync --extra data
uv run amnesia data gdelt examples/gdelt/universe.csv --start 2025-01-01 --out .amnesia/data/headlines.csv
uv run amnesia run examples/gdelt/audit-qwen4.yaml --yes
```

**Headlines.** These come from the [GDELT Project](https://www.gdeltproject.org/) DOC 2.0 API. GDELT permits unrestricted use, including commercial use, as long as it is cited. Every (company, month) window is queried the same way: same query, same relevance sort, same cap of 250 results. From each window we keep up to 8 headlines that name the company, picked by a stable hash. This keeps collection identical on both sides of any cutoff. A dataset whose collection changes over time will show "cutoff decay" that has nothing to do with the model. GDELT asks for at most one request every 5 seconds, and it sometimes throttles harder than that. The builder backs off and caches every response, so a full build takes hours but resumes where it stopped.

**Outcomes.** The outcome is the next-day return, minus SPY over the same day. It runs from the first market close *after* the headline was seen to the following close, so no price move from before the headline was public can leak in. Prices are downloaded at runtime with yfinance and cached under `.amnesia/`. Never commit them.

**Universe.** [universe.csv](universe.csv) lists large US companies whose names are unambiguous in headlines, together with stable brand aliases used for masking. Names like Target, Gap or Visa were left out, because too many headlines use those words for something else.

**Known limits.**
- GDELT titles carry tokenisation artefacts ("Nvidia ' s"), which `clean_title` repairs only partly.
- Some headlines mention a company only in passing.
- Qwen4's training cutoff is undisclosed, so the post-cutoff sample is short and the audit may well come back INCONCLUSIVE. With a model this new, that is an honest outcome.
