"""Tests for the web_search skill (E2). No test touches the network or a real key.

The live providers are tested with httpx.MockTransport: a fake server that answers
each request with whatever the test decides (results, a 429, a timeout).
"""

from types import SimpleNamespace

import httpx
import pytest

from agent.loop import run_agent
from agent.skills import search
from agent.skills.search import web_search


@pytest.fixture(autouse=True)
def no_real_settings(monkeypatch, tmp_path):
    """Mock mode, no keys, and a throwaway cache folder for every test."""
    monkeypatch.setenv('SEARCH_MODE', 'mock')
    monkeypatch.delenv('BRAVE_API_KEY', raising=False)
    monkeypatch.delenv('SERPAPI_API_KEY', raising=False)
    monkeypatch.setattr(search, 'CACHE_DIR', tmp_path / 'cache')


def fake_http(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


BRAVE_ANSWER = {
    'web': {
        'results': [
            {'title': f'Result {n}', 'url': f'https://example.com/{n}', 'description': f'Snippet {n}', 'age': 'x'}
            for n in range(1, 9)
        ]
    }
}


# Mock mode


def test_mock_mode_returns_saved_results_with_urls():
    output, is_error = web_search('current CEO of Anthropic')

    assert is_error is False
    assert 'Search results (mock)' in output
    assert 'Dario Amodei' in output
    assert 'https://en.wikipedia.org/wiki/Dario_Amodei' in output


def test_mock_mode_with_no_match_says_so():
    assert web_search('weather on Mars') == ('No results found (mock).', False)


def test_count_is_kept_between_1_and_5():
    output, _ = web_search('Anthropic CEO', count=1)
    assert '1. ' in output and '2. ' not in output

    output, _ = search.search('Anthropic CEO', 99, 'mock')
    assert output.count('https://') == 3  # all the mock has, never more than 5


def test_an_empty_query_is_an_error():
    assert web_search('   ')[1] is True


# Live providers, with a fake server


def test_brave_results_keep_only_title_url_and_snippet(monkeypatch):
    monkeypatch.setenv('BRAVE_API_KEY', 'test-key')
    seen = {}

    def handler(request):
        seen['token'] = request.headers['X-Subscription-Token']
        seen['q'] = request.url.params['q']
        return httpx.Response(200, json=BRAVE_ANSWER)

    output, is_error = search.search('anything', 5, 'brave', http=fake_http(handler))

    assert is_error is False
    assert seen == {'token': 'test-key', 'q': 'anything'}
    assert output.count('https://example.com/') == 5
    assert 'age' not in output


def test_serpapi_results_are_read_from_organic_results(monkeypatch):
    monkeypatch.setenv('SERPAPI_API_KEY', 'test-key')
    answer = {'organic_results': [{'title': 'Python', 'link': 'https://python.org', 'snippet': 'Home'}]}

    output, is_error = search.search('python', 5, 'serpapi', http=fake_http(lambda r: httpx.Response(200, json=answer)))

    assert is_error is False
    assert 'https://python.org' in output


def test_a_missing_key_is_an_error_not_a_crash():
    output, is_error = search.search('anything', 5, 'brave')

    assert is_error is True
    assert 'BRAVE_API_KEY is missing' in output


def test_a_429_tells_the_model_to_stop_searching(monkeypatch):
    monkeypatch.setenv('BRAVE_API_KEY', 'test-key')

    output, is_error = search.search('anything', 5, 'brave', http=fake_http(lambda r: httpx.Response(429)))

    assert is_error is True
    assert '429' in output


def test_a_timeout_is_an_error_not_a_crash(monkeypatch):
    monkeypatch.setenv('BRAVE_API_KEY', 'test-key')

    def handler(request):
        raise httpx.ReadTimeout('too slow', request=request)

    output, is_error = search.search('anything', 5, 'brave', http=fake_http(handler))

    assert is_error is True
    assert 'timed out' in output


def test_an_unknown_mode_is_an_error():
    assert search.search('anything', 5, 'google')[1] is True


def test_the_same_search_twice_uses_the_cache(monkeypatch):
    monkeypatch.setenv('BRAVE_API_KEY', 'test-key')
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json=BRAVE_ANSWER)

    first, _ = search.search('anything', 5, 'brave', http=fake_http(handler))
    second, _ = search.search('Anything', 5, 'brave', http=fake_http(handler))

    assert len(calls) == 1
    assert 'cached' in second
    assert first.split('\n', 1)[1] == second.split('\n', 1)[1]


# The whole loop, against mock search


class FakeClient:
    """Stands in for Claude: asks for one search, then answers."""

    def __init__(self):
        self.sent = []
        self.messages = self

    def create(self, **kwargs):
        self.sent.append({**kwargs, 'messages': list(kwargs['messages'])})
        if len(self.sent) == 1:
            call = SimpleNamespace(type='tool_use', id='call_1', name='web_search', input={'query': 'Anthropic CEO'})
            return SimpleNamespace(stop_reason='tool_use', content=[call])
        answer = SimpleNamespace(type='text', text='Dario Amodei (https://en.wikipedia.org/wiki/Dario_Amodei).')
        return SimpleNamespace(stop_reason='end_turn', content=[answer])


def test_the_loop_runs_against_mock_search_with_no_network():
    client = FakeClient()

    answer = run_agent('Who is the CEO of Anthropic?', client=client, verbose=False)

    assert 'Dario Amodei' in answer
    assert 'web_search' in [tool['name'] for tool in client.sent[0]['tools']]
    result = client.sent[1]['messages'][-1]['content'][0]
    assert result['tool_use_id'] == 'call_1'
    assert result['is_error'] is False
    assert 'https://en.wikipedia.org/wiki/Dario_Amodei' in result['content']
