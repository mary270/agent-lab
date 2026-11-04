"""Tests for the E6 demo helpers. The questions themselves need a real model, so run demo.py."""

import demo
from agent import hooks
from agent.skills.search import web_search


def test_check_lists_the_missing_words_and_ignores_case():
    assert demo.check('It was adamw, by Loshchilov.', ['AdamW', 'Loshchilov']) == []
    assert demo.check('It was Adam.', ['AdamW', 'Adam']) == ['AdamW']
    assert demo.check('Aidan Gómez', ['Gomez']) == []


def test_tools_used_only_counts_calls_since_the_question_started():
    hooks.LOG_FILE.parent.mkdir()
    hooks.LOG_FILE.write_text('{"tool": "old"}\n{"tool": "recall"}\n{"tool": "web_search"}\n', encoding='utf-8')

    assert demo.tools_used(1) == ['recall', 'web_search']
    assert demo.log_length() == 3


def test_tools_used_with_no_log_yet():
    assert demo.tools_used(0) == []
    assert demo.log_length() == 0


def test_every_question_has_expected_words():
    assert len(demo.QUESTIONS) == 3
    assert all(item['expected'] for item in demo.QUESTIONS)


def test_mock_search_covers_the_three_questions(monkeypatch):
    monkeypatch.setenv('SEARCH_MODE', 'mock')

    assert 'Loshchilov' in web_search('AdamW paper authors')[0]
    assert 'Gomez' in web_search('Attention Is All You Need authors')[0]
    assert 'Aidan Gomez' in web_search('Cohere founders')[0]
    assert '1937' in web_search('mel scale history')[0]
