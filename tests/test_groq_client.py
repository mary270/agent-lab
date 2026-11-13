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
    client, _ = client_for(httpx.Response(500, text='server error'))

    with pytest.raises(RuntimeError) as error:
        run_agent('Time?', client=client, verbose=False)

    assert '500' in str(error.value)
    assert 'test-key' not in str(error.value)


def test_a_rate_limit_waits_and_tries_again():
    waits = []
    replies = [httpx.Response(429, headers={'retry-after': '1.5'}), reply({'content': 'Done.'})]
    http = httpx.Client(transport=httpx.MockTransport(lambda request: replies.pop(0)))

    answer = run_agent('Time?', client=GroqClient(http=http, sleep=waits.append), verbose=False)

    assert answer == 'Done.'
    assert waits == [1.5]


def test_it_gives_up_on_a_limit_that_lasts_too_long():
    waits = []
    http = httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(429, headers={'retry-after': '3600'}))
    )

    with pytest.raises(RuntimeError, match='429'):
        run_agent('Time?', client=GroqClient(http=http, sleep=waits.append), verbose=False)

    assert waits == []


def test_no_tools_are_sent_when_use_tools_is_off():
    client, sent = client_for(reply({'content': 'ok'}))

    run_agent('Hi', client=client, use_tools=False, verbose=False)

    assert 'tools' not in sent[0]


def test_a_bad_tool_call_from_the_model_is_tried_again():
    waits = []
    replies = [
        httpx.Response(400, json={'error': {'code': 'tool_use_failed'}}),
        reply({'content': 'Done.'}),
    ]
    http = httpx.Client(transport=httpx.MockTransport(lambda request: replies.pop(0)))

    answer = run_agent('Hi', client=GroqClient(http=http, sleep=waits.append), verbose=False)

    assert answer == 'Done.'
    assert len(waits) == 1


def test_no_tools_mode_tells_the_model_it_has_none():
    client, sent = client_for(reply({'content': 'ok'}))

    run_agent('Hi', client=client, use_tools=False, verbose=False)

    assert 'no tools' in sent[0]['messages'][0]['content']


def test_token_counts_are_passed_on_under_anthropics_names():
    answer = httpx.Response(
        200,
        json={'choices': [{'message': {'content': 'Hi.'}}], 'usage': {'prompt_tokens': 120, 'completion_tokens': 8}},
    )
    client, _ = client_for(answer)

    response = client.messages.create(max_tokens=10, tools=[], messages=[{'role': 'user', 'content': 'Hi'}])

    assert (response.usage.input_tokens, response.usage.output_tokens) == (120, 8)


def test_an_answer_without_token_counts_reports_zero():
    client, _ = client_for(reply({'content': 'Hi.'}))

    response = client.messages.create(max_tokens=10, tools=[], messages=[{'role': 'user', 'content': 'Hi'}])

    assert (response.usage.input_tokens, response.usage.output_tokens) == (0, 0)
