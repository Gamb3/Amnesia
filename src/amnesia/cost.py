"""Cost estimation and the budget guard.

There is deliberately no built-in price table: prices change, and a stale
default is worse than none. Give your own $/million-token prices.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from functools import lru_cache

from pydantic import BaseModel, ConfigDict


class Pricing(BaseModel):
    """USD per million tokens."""

    model_config = ConfigDict(frozen=True)

    input_per_mtok: float = 0.0
    output_per_mtok: float = 0.0

    def cost(self, tokens_in: float, tokens_out: float) -> float:
        return (tokens_in * self.input_per_mtok + tokens_out * self.output_per_mtok) / 1e6


class CostEstimate(BaseModel):
    calls_total: int
    calls_cached: int
    calls_to_make: int
    tokens_in: int
    tokens_out_max: int
    usd: float
    priced: bool
    tokenizer: str
    notes: list[str] = []

    def __str__(self) -> str:
        cost = f"${self.usd:,.2f}" if self.priced else "unknown (no pricing given)"
        lines = [
            f"calls        {self.calls_total:,} total · {self.calls_cached:,} cached · "
            f"{self.calls_to_make:,} to make",
            f"tokens       ~{self.tokens_in:,} in · ≤{self.tokens_out_max:,} out "
            f"({self.tokenizer})",
            f"cost (max)   {cost}",
        ]
        lines += [f"note         {n}" for n in self.notes]
        return "\n".join(lines)


@lru_cache(maxsize=1)
def token_counter() -> tuple[str, Callable[[str], int]]:
    """tiktoken if installed (the [tokens] extra), else ~4 characters per token."""
    try:
        import tiktoken

        enc = tiktoken.get_encoding("o200k_base")
        return "tiktoken o200k_base", lambda s: len(enc.encode(s))
    except Exception:  # missing package, or encoding files unavailable offline
        return "≈ chars/4", lambda s: max(1, round(len(s) / 4))


class BudgetExceeded(RuntimeError):
    """The next call could push spend past the budget.

    Completed calls are cached: re-run with a higher budget to resume."""


INPUT_TOKEN_MARGIN = 1.25  # reservations assume 25 % more input tokens than estimated


class BudgetGuard:
    """Reserves each call's estimated worst-case cost before it is sent; settles to the
    actual usage after.

    No call is sent unless spent + reserved + its reservation fits in the budget, so spend
    stays within budget whenever reservations are upper bounds. Token counts are estimates,
    though: if a call turns out to cost more than it reserved, every later reservation is
    scaled up by the worst ratio seen so far. An underestimate can then only overshoot by
    the calls already in flight at that moment.
    """

    def __init__(self, budget_usd: float | None) -> None:
        self.budget = budget_usd
        self.spent = 0.0
        self.reserved = 0.0
        self.scale = 1.0
        self._lock = threading.Lock()

    def try_reserve(self, estimate: float) -> float | None:
        """Reserve for a call estimated to cost `estimate`. Returns the amount reserved,
        or None if it doesn't fit."""
        with self._lock:
            amount = estimate * self.scale
            if self.budget is not None and self.spent + self.reserved + amount > self.budget:
                return None
            self.reserved += amount
            return amount

    def settle(self, estimate: float, reserved: float, actual: float) -> None:
        with self._lock:
            self.reserved -= reserved
            self.spent += actual
            if estimate > 0 and actual > estimate * self.scale:
                self.scale = max(self.scale, 1.1 * actual / estimate)
