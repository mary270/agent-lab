"""Settings shared by every test."""

import pytest

from agent import hooks


@pytest.fixture(autouse=True)
def log_to_a_temporary_file(monkeypatch, tmp_path):
    """Tests never write to the real logs/tool_calls.jsonl."""
    monkeypatch.setattr(hooks, 'LOG_FILE', tmp_path / 'logs' / 'tool_calls.jsonl')
