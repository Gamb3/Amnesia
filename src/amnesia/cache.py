"""Prediction cache: re-running an audit never pays for the same call twice."""

from __future__ import annotations

import math
import sqlite3
import threading
import time
from datetime import date
from pathlib import Path
from typing import Protocol

from amnesia.predictors.base import Prediction, stable_hash

DEFAULT_CACHE_PATH = Path(".amnesia") / "cache.sqlite"


def cache_key(fingerprint: str, text: str, d: date | None, repeat: int) -> str:
    """repeat is part of the key so n_repeats=5 really makes 5 calls."""
    return stable_hash([fingerprint, text, d.isoformat() if d else None, repeat])


class Cache(Protocol):
    def get(self, key: str) -> Prediction | None: ...
    def put(self, key: str, pred: Prediction) -> None: ...
    def __contains__(self, key: str) -> bool: ...
    def close(self) -> None: ...


class MemoryCache:
    def __init__(self) -> None:
        self._d: dict[str, Prediction] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> Prediction | None:
        with self._lock:
            return self._d.get(key)

    def put(self, key: str, pred: Prediction) -> None:
        with self._lock:
            self._d[key] = pred

    def __contains__(self, key: str) -> bool:
        with self._lock:
            return key in self._d

    def __len__(self) -> int:
        return len(self._d)

    def close(self) -> None:
        pass


class SQLiteCache:
    """One table keyed by hash(model fingerprint, text, date, repeat index). Thread-safe."""

    def __init__(self, path: str | Path = DEFAULT_CACHE_PATH) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS predictions ("
                " key TEXT PRIMARY KEY, value REAL, raw TEXT,"
                " tokens_in INTEGER, tokens_out INTEGER, created_at REAL)"
            )
            self._conn.commit()

    def get(self, key: str) -> Prediction | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value, raw, tokens_in, tokens_out FROM predictions WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        value = math.nan if row[0] is None else float(row[0])
        return Prediction(value=value, raw=row[1], tokens_in=row[2], tokens_out=row[3])

    def put(self, key: str, pred: Prediction) -> None:
        value = None if math.isnan(pred.value) else pred.value
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO predictions VALUES (?, ?, ?, ?, ?, ?)",
                (key, value, pred.raw, pred.tokens_in, pred.tokens_out, time.time()),
            )
            self._conn.commit()

    def __contains__(self, key: str) -> bool:
        with self._lock:
            return (
                self._conn.execute("SELECT 1 FROM predictions WHERE key = ?", (key,)).fetchone()
                is not None
            )

    def __len__(self) -> int:
        with self._lock:
            n = self._conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        return int(n)

    def close(self) -> None:
        with self._lock:
            self._conn.close()
