from datetime import datetime

import pytest

import shop


@pytest.fixture(autouse=True)
def monday_evening(monkeypatch):
    """Monday 14 December 2026, 19:00, with a fresh calendar."""
    clock = datetime(2026, 12, 14, 19, 0, tzinfo=shop.DUBAI)
    monkeypatch.setattr(shop, "now", lambda: clock)
    shop.reset()
