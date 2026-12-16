# Real-data example: GDELT headlines

Audits a local model on news headlines about 80 large US companies, January 2025 onward.

```
uv sync --extra data
uv run amnesia data gkg examples/gdelt/universe.csv --start 2025-01-01 --out .amnesia/data/headlines.csv
uv run amnesia run examples/gdelt/audit-qwen4.yaml --yes
```

**Headlines.** These come from the [GDELT Project](https://www.gdeltproject.org/), which permits unrestricted use, including commercial use, as long as it is cited. `amnesia data gkg` reads GDELT's bulk GKG 2.1 files. GDELT publishes one every 15 minutes, each about 5 MB zipped, holding 1,000–1,500 English web articles with their page titles. The builder reads the same four slots every day (00:00, 06:00, 12:00 and 18:00 UTC; change them with `--slots`). If a slot's file is missing or empty, it reads the next file in that hour. It then:

1. keeps titles that name a company in the universe;
2. drops noise (see below);
3. drops repeated headlines (syndication), keeping the first sighting;
4. keeps up to 8 headlines per company per month, picked by a stable hash.

Collection is identical on both sides of any cutoff. That matters, because a dataset whose collection changes over time will show "cutoff decay" that has nothing to do with the model. A full build reads about 2,800 files (about 15 GB). The zips are never stored. Only the matching titles of each file are cached under `.amnesia/gkg/`, so a build resumes where it stopped and later runs are instant.

`amnesia data gdelt` builds the same kind of dataset from the DOC 2.0 API instead. GDELT throttles that API heavily (it asks for at most one request every 5 seconds and often refuses more), so prefer the bulk files.

**Noise filters.** These are applied the same way to every day. The build prints how many headlines each filter dropped.
- *Holdings notices*: auto-generated "X LLC Sells 225 Shares of PepsiCo (NASDAQ:PEP)" posts.
- *The company is the analyst*: "Cummins Price Target Lowered at Citigroup" is dropped for Citigroup and kept for Cummins.
- *Shopping*: "Best Apple deal: save $400…", "50% off".
- *Viewing guides*: "How to watch…", "trailer", episode recaps.

**Outcomes.** The outcome is the next-day return, minus SPY over the same day. It runs from the first market close *after* the headline was seen to the following close, so no price move from before the headline was public can leak in. Prices are downloaded at runtime with yfinance and cached under `.amnesia/`. Never commit them. Today's row is dropped until the market has closed.

**Universe.** [universe.csv](universe.csv) lists large US companies whose names are unambiguous in headlines. Names like Target, Gap or Visa were left out, because too many headlines use those words for something else. The columns are:
- `aliases`: brands that masking hides.
- `match`: the aliases that count as a mention. ESPN, YouTube or iPhone are masked but do not count, because headlines that name them are rarely about the parent's stock.
- `exclude`: phrases that are not the company, such as "Doug Ford" or "Amazon rainforest".

A name matches as written or in capitals ("Apple", "APPLE"), never in lower case ("apple").

**Known limits.**
- Some headlines mention a company only in passing, or are product coverage that rarely moves the stock.
- The GKG "seen" time is when GDELT processed the article, which can be hours after publication. Outcomes start from the next close after that time, so this can only make them later, never earlier.
- GDELT published no GKG files from 14 June to 2 July 2025, so June 2025 has fewer headlines (371 against about 540 in other months in the reference build).
- Some noise gets past the filters, for example "Amazon deforestation" or "Wells Fargo Arena". It is spread evenly over time, so it weakens the signal without biasing the before/after comparison.
- Qwen4's training cutoff is undisclosed, so the post-cutoff sample is short and the audit may well come back INCONCLUSIVE. With a model this new, that is an honest outcome.
