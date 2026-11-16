"""Settings shared by every test."""

import pytest

from agent import hooks, tracing, transcripts
from agent.skills import memory


@pytest.fixture(autouse=True)
def log_to_a_temporary_file(monkeypatch, tmp_path):
    """Tests never write to the real logs/tool_calls.jsonl."""
    monkeypatch.setattr(hooks, 'LOG_FILE', tmp_path / 'logs' / 'tool_calls.jsonl')


@pytest.fixture(autouse=True)
def trace_to_a_temporary_file(monkeypatch, tmp_path):
    """Tests never write to the real logs/traces.jsonl or logs/transcripts/."""
    monkeypatch.setattr(tracing, 'TRACE_FILE', tmp_path / 'logs' / 'traces.jsonl')
    monkeypatch.setattr(transcripts, 'TRANSCRIPT_DIR', tmp_path / 'logs' / 'transcripts')


@pytest.fixture(autouse=True)
def memory_in_a_temporary_folder(monkeypatch, tmp_path):
    """Tests never touch the real memory/ or chroma/ folders."""
    monkeypatch.setattr(memory, 'FACTS_FILE', tmp_path / 'memory' / 'facts.json')
    monkeypatch.setattr(memory, 'CHROMA_DIR', tmp_path / 'chroma')
