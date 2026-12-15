from __future__ import annotations

import socket

import pandas as pd
import pytest

from amnesia.synthetic import make_demo_dataset


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any attempt to open a real socket fails the test. HTTP tests use httpx.MockTransport."""

    def guard(*args: object, **kwargs: object) -> None:
        raise RuntimeError("tests must not touch the network")

    monkeypatch.setattr(socket.socket, "connect", guard)


@pytest.fixture(scope="session")
def demo_df() -> pd.DataFrame:
    return make_demo_dataset(n_items=1500, seed=3)


@pytest.fixture
def small_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "text": [
                "Acme Corp beats estimates on March 4, 2024",
                "$ACME misses estimates, revenue down 5%",
                "Globex (NYSE: GBX) raises guidance for fiscal 2025",
            ],
            "date": ["2024-03-04", "2024-07-01", "2025-02-01"],
            "entity": ["Acme Corp", "Acme Corp", "Globex"],
            "ticker": ["ACME", "ACME", "GBX"],
            "aliases": ["Wile Coyote; RoadRunner 3000", "", '["Hank Scorpio"]'],
            "outcome": [0.01, -0.02, 0.005],
        }
    )
