"""Shared plumbing for HTTP adapters: prompt rendering, retries, one-time warnings."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from datetime import date
from typing import Any

import httpx

RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


def render_prompt(template: str, text: str, d: date | None) -> str:
    """Fill `{text}` and `{date}`. Plain replacement, so other braces in the prompt are safe."""
    return template.replace("{text}", text).replace(
        "{date}", d.isoformat() if d is not None else "an unknown date"
    )


class WarningsMixin:
    """Collect warnings once per kind, thread-safely; surfaced in the audit report."""

    def _init_warnings(self) -> None:
        self._warn_lock = threading.Lock()
        self._warnings: dict[str, str] = {}

    def _warn_once(self, kind: str, message: str) -> None:
        import warnings

        with self._warn_lock:
            if kind in self._warnings:
                return
            self._warnings[kind] = message
        warnings.warn(message, stacklevel=3)

    def get_warnings(self) -> list[str]:
        with self._warn_lock:
            return list(self._warnings.values())


def post_with_retries(
    client: httpx.Client,
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    max_retries: int,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """POST JSON with exponential backoff on rate limits, server errors and transport errors."""
    attempt = 0
    while True:
        try:
            resp = client.post(url, json=payload, headers=headers)
        except httpx.TransportError:
            if attempt >= max_retries:
                raise
        else:
            if resp.status_code < 400:
                data = resp.json()
                if not isinstance(data, dict):
                    raise ValueError(f"unexpected response body from {url}: {data!r}")
                return data
            if resp.status_code not in RETRY_STATUS or attempt >= max_retries:
                body = resp.text[:300]
                raise httpx.HTTPStatusError(
                    f"{resp.status_code} from {url}: {body}", request=resp.request, response=resp
                )
            retry_after = resp.headers.get("retry-after")
            if retry_after and retry_after.replace(".", "", 1).isdigit():
                sleep(min(float(retry_after), 60.0))
                attempt += 1
                continue
        sleep(min(0.5 * 2**attempt, 20.0))
        attempt += 1
