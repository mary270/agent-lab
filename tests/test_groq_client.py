"""Tests for the Groq adapter, with a fake Groq server. No key or network needed."""

import json

import httpx
import pytest

from agent.groq_client import GroqClient
from agent.loop import run_agent


@pytest.fixture(autouse=True)
def groq_settings(monkeypatch):
    monkeypatch.setenv('GROQ_API_KEY', 'test-key')
    monkeypatch.delenv('GROQ_MODEL', raising=False)
    monkeypatch.setenv('SEARCH_MODE', 'mock')


def reply(message):
    return httpx.Response(200, json={'choices': [{'message': message}]})


def tool_call(name, arguments, call_id='call_1'):
    return {'id': call_id, 'type': 'function', 'function': {'name': name, 'arguments': arguments}}


def client_for(*replies):
    """A GroqClient talking to a fake server. Returns it and the request bodies it received."""
    sent = []
    queue = list(replies)

    def handler(request):
        sent.append(json.loads(request.content))
        return queue.pop(0)

    return GroqClient(http=httpx.Client(transport=httpx.MockTransport(handler))), sent


def test_the_whole_loop_runs_a_tool_on_groq():
    client, sent = client_for(
        reply({'content': None, 'tool_calls': [tool_call('web_search', '{"query": "Anthropic CEO"}')]}),
        reply({'content': 'Dario Amodei.'}),
    )

    answer = run_agent('Who runs Anthropic?', client=client, verbose=False)

    assert answer == 'Dario Amodei.'
    assert sent[0]['tools'][0]['type'] == 'function'
    assert 'web_search' in [tool['function']['name'] for tool in sent[0]['tools']]
    assert sent[0]['messages'][0]['role'] == 'system'
    assistant, tool = sent[1]['messages'][2:4]
    assert assistant['tool_calls'][0]['function']['name'] == 'web_search'
    assert tool['role'] == 'tool'
    assert tool['tool_call_id'] == 'call_1'
    assert 'Dario Amodei' in tool['content']


def test_a_tool_error_is_marked_in_the_text():
    client, sent = client_for(
        reply({'content': None, 'tool_calls': [tool_call('get_current_time', '{"timezone": "Mars/Base"}')]}),
        reply({'content': 'Sorry.'}),
    )

    run_agent('Time on Mars?', client=client, verbose=False)

    assert sent[1]['messages'][-1]['content'].startswith('Error: Unknown timezone')


def test_broken_json_arguments_go_back_as_a_bad_arguments_error():
    client, sent = client_for(
        reply({'content': None, 'tool_calls': [tool_call('get_current_time', '{not json')]}),
        reply({'content': 'Sorry.'}),
    )

    run_agent('Time?', client=client, verbose=False)

    assert 'Bad arguments' in sent[1]['messages'][-1]['content']


def test_a_forced_tool_is_translated():
    client, sent = client_for(reply({'content': 'ok'}))

    run_agent('Time?', client=client, tool_choice={'type': 'tool', 'name': 'get_current_time'}, verbose=False)

    assert sent[0]['tool_choice'] == {'type': 'function', 'function': {'name': 'get_current_time'}}


def test_a_missing_key_says_so(monkeypatch):
    monkeypatch.delenv('GROQ_API_KEY')

    with pytest.raises(RuntimeError, match='GROQ_API_KEY is missing'):
        GroqClient()


def test_an_error_from_groq_is_reported_without_the_key():
    client, _ = client_for(httpx.Response(429, text='rate limited'))

    with pytest.raises(RuntimeError) as error:
        run_agent('Time?', client=client, verbose=False)

    assert '429' in str(error.value)
    assert 'test-key' not in str(error.value)
