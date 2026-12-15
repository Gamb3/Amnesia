"""Adapter for any OpenAI-compatible chat-completions endpoint (OpenAI, DeepSeek, vLLM,
Ollama's /v1, LM Studio, …). Plain httpx, no SDK."""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable
from datetime import date
from typing import Any

import httpx

from amnesia.predictors._http import WarningsMixin, post_with_retries, render_prompt
from amnesia.predictors.base import Prediction, stable_hash
from amnesia.predictors.parsers import Parser, get_parser, parser_id

REASONING_WARNING = (
    "{model} returned reasoning output. Reasoning models can multiply output tokens 50–100×, "
    "and the cost estimate assumed at most max_tokens={max_tokens} per call. Prefer a "
    "non-reasoning model, or disable reasoning, before running a large audit."
)


class OpenAICompatible(WarningsMixin):
    """Score text with a chat-completions model.

    `prompt` must contain `{text}` and may contain `{date}`. The reply is turned
    into a float by `parser` ('number', 'label', 'regex:<pattern>' or a callable).
    The API key is read from the environment variable `api_key_env` (never
    stored in config), unless `api_key` is given directly.
    """

    is_free = False

    def __init__(
        self,
        base_url: str,
        model: str,
        prompt: str,
        parser: str | Parser = "number",
        *,
        system: str | None = None,
        api_key: str | None = None,
        api_key_env: str | None = "OPENAI_API_KEY",
        max_tokens: int = 16,
        temperature: float = 0.0,
        timeout: float = 60.0,
        max_retries: int = 4,
        extra_body: dict[str, Any] | None = None,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if "{text}" not in prompt:
            raise ValueError("prompt must contain the placeholder {text}")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.prompt = prompt
        self.system = system
        self.parser = get_parser(parser)
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_retries = max_retries
        self.extra_body = dict(extra_body or {})
        self._api_key = (
            api_key
            if api_key is not None
            else (os.environ.get(api_key_env) if api_key_env else None)
        )
        self._api_key_env = api_key_env
        self._client = client or httpx.Client(timeout=timeout)
        self._sleep = sleep
        self._init_warnings()

    # -- runner hooks ---------------------------------------------------------------
    def fingerprint(self) -> str:
        return "openai_compat:" + stable_hash(
            {
                "base_url": self.base_url,
                "model": self.model,
                "prompt": self.prompt,
                "system": self.system,
                "parser": parser_id(self.parser),
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "extra_body": self.extra_body,
            }
        )

    def render_prompt(self, text: str, d: date | None = None) -> str:
        rendered = render_prompt(self.prompt, text, d)
        return f"{self.system}\n{rendered}" if self.system else rendered

    # -- predictor ------------------------------------------------------------------
    def predict(self, text: str, date: date | None = None) -> float:
        return self.predict_with_usage(text, date).value

    def predict_with_usage(self, text: str, d: date | None = None) -> Prediction:
        messages: list[dict[str, str]] = []
        if self.system:
            messages.append({"role": "system", "content": self.system})
        messages.append({"role": "user", "content": render_prompt(self.prompt, text, d)})
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            **self.extra_body,
        }
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        data = post_with_retries(
            self._client,
            f"{self.base_url}/chat/completions",
            payload,
            headers,
            self.max_retries,
            self._sleep,
        )
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        usage = data.get("usage") or {}
        self._check_reasoning(message, content, usage)
        value = self.parser(content)
        if math.isnan(value):
            self._warn_once("parse", f"could not parse a number from a reply such as {content!r}")
        return Prediction(
            value=value,
            raw=content,
            tokens_in=usage.get("prompt_tokens"),
            tokens_out=usage.get("completion_tokens"),
        )

    def _check_reasoning(
        self, message: dict[str, Any], content: str, usage: dict[str, Any]
    ) -> None:
        details = usage.get("completion_tokens_details") or {}
        reasoning_tokens = details.get("reasoning_tokens") or 0
        if (
            reasoning_tokens > 0
            or message.get("reasoning_content")
            or message.get("reasoning")
            or "<think>" in content.lower()
        ):
            self._warn_once(
                "reasoning",
                REASONING_WARNING.format(model=self.model, max_tokens=self.max_tokens),
            )

    def close(self) -> None:
        self._client.close()
