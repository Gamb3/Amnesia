"""Propensity (planned, v0.2): the Lookahead Propensity (LAP) test of Gao, Jiang & Yan (2025).

TODO(v0.2):
- Needs token log-probabilities, which many hosted APIs don't expose, so run it on a
  local open-weights "familiarity scorer" (Ollama / HF transformers) separate from the
  predictor being audited.
- Compute per-item familiarity of the text, test whether prediction accuracy rises with it,
  following the paper's statistic. Check traceguard's `contamination-hf` extra first to
  avoid duplicating it.
"""

from amnesia.probes._planned import _Planned


class Propensity(_Planned):
    name = "Propensity"
    version = "v0.2"
