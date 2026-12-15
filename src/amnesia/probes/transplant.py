"""Transplant (planned, v0.3): swap the company, keep the text.

TODO(v0.3):
- Input: a user-supplied peer map (same sector, similar size): {company A: [B, C, ...]}.
- Replace A's name/ticker/aliases with B's, re-score, and measure whether the forecast
  moves toward what B actually did next. If it does, the model is reading the name, not
  the news. Report corr(forecast change, B's realised outcome) with a bootstrap CI.
"""

from amnesia.probes._planned import _Planned


class Transplant(_Planned):
    name = "Transplant"
    version = "v0.3"
