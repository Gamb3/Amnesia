"""Recall (planned, v0.2): ask the model directly what happened next.

TODO(v0.2):
- Prompt: "Did {entity}'s stock go up or down in the trading day after {date}?" with no text.
- Score accuracy per item vs the realised sign; flag items answered right far above chance
  (binomial test over repeats, or calibrated confidence if the model exposes it).
- Re-score the main metric with flagged items removed and report the drop.
- Run pre and post cutoff: post-cutoff accuracy is the chance baseline.
"""

from amnesia.probes._planned import _Planned


class Recall(_Planned):
    name = "Recall"
    version = "v0.2"
