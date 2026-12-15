"""Adapter for a local Ollama server (native /api/generate endpoint). Free to run."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from datetime import date
from typing import Any

import httpx

from amnesia.predictors._http import WarningsMixin, post_with_retries, render_prompt
from amnesia.predictors.base import Prediction, stable_hash
from amnesia.predictors.parsers import Parser, get_parser, parser_id


class Ollama(WarningsMixin):
    """Score text with a model served by Ollama (default http://localhost:11434).

    `num_ctx` defaults to a small 2048-token context. Scoring prompts are short, and a
    large context reserves KV-cache memory that can push model layers off the GPU:
    for one 35B MoE model, num_ctx=131072 ran 64 % on CPU at ~4 s/call, while
    num_ctx=1024 ran fully on GPU at ~0.26 s/call.
    """

    is_free = True

    def __init__(
        self,
        model: str,
        prompt: str,
        parser: str | Parser = "number",
        *,
        host: str = "http://localhost:11434",
        max_tokens: int = 16,
        temperature: float = 0.0,
        seed: int | None = 0,
        think: bool | None = False,
        num_ctx: int | None = 2048,
        timeout: float = 120.0,
        max_retries: int = 2,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if "{text}" not in prompt:
            raise ValueError("prompt must contain the placeholder {text}")
        self.model = model
        self.prompt = prompt
        self.parser = get_parser(parser)
        self.host = host.rstrip("/")
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.seed = seed
        self.think = think
        self.num_ctx = num_ctx
        self.max_retries = max_retries
        self._client = client or httpx.Client(timeout=timeout)
        self._sleep = sleep
        self._init_warnings()

    def fingerprint(self) -> str:
        return "ollama:" + stable_hash(
            {
                "host": self.host,
                "model": self.model,
                "prompt": self.prompt,
                "parser": parser_id(self.parser),
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "seed": self.seed,
                "think": self.think,
                "num_ctx": self.num_ctx,
            }
        )

    def render_prompt(self, text: str, d: date | None = None) -> str:
        return render_prompt(self.prompt, text, d)

    def predict(self, text: str, date: date | None = None) -> float:
        return self.predict_with_usage(text, date).value

    def predict_with_usage(self, text: str, d: date | None = None) -> Prediction:
        options: dict[str, Any] = {"temperature": self.temperature, "num_predict": self.max_tokens}
        if self.seed is not None:
            options["seed"] = self.seed
        if self.num_ctx is not None:
            options["num_ctx"] = self.num_ctx
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": render_prompt(self.prompt, text, d),
            "stream": False,
            "options": options,
        }
        if self.think is not None:
            payload["think"] = self.think
        data = post_with_retries(
            self._client, f"{self.host}/api/generate", payload, {}, self.max_retries, self._sleep
        )
        content = str(data.get("response") or "")
        if data.get("thinking") or "<think>" in content.lower():
            self._warn_once(
                "reasoning",
                f"{self.model} produced reasoning output; it is slower and may be truncated by "
                f"max_tokens={self.max_tokens}. Pass think=False or pick a non-reasoning model.",
            )
        n_in = data.get("prompt_eval_count")
        if self.num_ctx and isinstance(n_in, int) and n_in >= self.num_ctx - self.max_tokens:
            self._warn_once(
                "context",
                f"a prompt used {n_in} tokens with num_ctx={self.num_ctx}; Ollama truncates "
                "silently, so raise num_ctx for long texts.",
            )
        value = self.parser(content)
        if math.isnan(value):
            self._warn_once("parse", f"could not parse a number from a reply such as {content!r}")
        return Prediction(
            value=value,
            raw=content,
            tokens_in=data.get("prompt_eval_count"),
            tokens_out=data.get("eval_count"),
        )

    def close(self) -> None:
        self._client.close()
