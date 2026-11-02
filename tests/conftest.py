"""Shared test fixtures."""

import pytest

import src.history as history


@pytest.fixture(autouse=True)
def isolated_history(tmp_path, monkeypatch):
    """Keep generated reports out of the repository during tests."""
    monkeypatch.setattr(history, "REPORTS_DIR", tmp_path / "reports")
