"""Tests run without prompts_frozen.json unless a test is about freezing itself (tests/test_gpu_side_*.py clear this)."""
import pytest


@pytest.fixture(autouse=True)
def _allow_unfrozen_by_default(monkeypatch):
    monkeypatch.setenv("RCC_ALLOW_UNFROZEN", "1")
