"""Tests for the loop (E1). A fake client stands in for Claude, so they need no key or network."""

from types import SimpleNamespace

from agent.loop import run_agent
from agent.skills.clock import get_current_time


def text(value):
    return SimpleNamespace(type='text', text=value)


def tool_use(timezone, call_id='call_1'):
    return SimpleNamespace(type='tool_use', id=call_id, name='get_current_time', input={'timezone': timezone})


class FakeClient:
    """Answers with the replies it was given, one per call, and keeps what it was sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.sent = []
        self.messages = self

    def create(self, **kwargs):
        # A copy: the loop keeps appending to the same list after this call.
        self.sent.append({**kwargs, 'messages': list(kwargs['messages'])})
        stop_reason, content = self.replies.pop(0) if self.replies else ('tool_use', [tool_use('UTC')])
        return SimpleNamespace(stop_reason=stop_reason, content=content)


def test_a_tool_call_is_run_and_its_result_sent_back():
    client = FakeClient(
        ('tool_use', [tool_use('Asia/Tokyo')]),
        ('end_turn', [text('It is 9 pm in Tokyo.')]),
    )

    answer = run_agent('Time in Tokyo?', client=client, verbose=False)

    assert answer == 'It is 9 pm in Tokyo.'
    second_call = client.sent[1]['messages']
    result = second_call[-1]['content'][0]
    assert result['type'] == 'tool_result'
    assert result['tool_use_id'] == 'call_1'
    assert result['is_error'] is False
    assert 'JST' in result['content']


def test_the_loop_stops_at_max_steps():
    client = FakeClient()  # asks for a tool on every turn, for ever

    answer = run_agent('Loop for ever', client=client, max_steps=3, verbose=False)

    assert 'MAX_STEPS' in answer
    assert len(client.sent) == 3


def test_an_unknown_timezone_is_an_error_the_model_can_read():
    output, is_error = get_current_time('Mars/Olympus')

    assert is_error is True
    assert 'Unknown timezone' in output


def test_an_unknown_tool_does_not_crash_the_loop():
    bad = SimpleNamespace(type='tool_use', id='call_9', name='launch_rocket', input={})
    client = FakeClient(('tool_use', [bad]), ('end_turn', [text('Sorry, I cannot.')]))

    assert run_agent('Launch', client=client, verbose=False) == 'Sorry, I cannot.'
    assert client.sent[1]['messages'][-1]['content'][0]['is_error'] is True


# Week 5a: one loop, several agents. tools= and system= give an agent its own job.


def test_an_agent_is_sent_only_its_own_tools():
    client = FakeClient(('end_turn', [text('Done.')]))

    run_agent('Time?', client=client, verbose=False, tools=['get_current_time'])

    assert [tool['name'] for tool in client.sent[0]['tools']] == ['get_current_time']


def test_without_a_tool_list_the_agent_has_every_skill_as_before():
    client = FakeClient(('end_turn', [text('Done.')]))

    run_agent('Time?', client=client, verbose=False)

    assert len(client.sent[0]['tools']) > 1


def test_a_tool_outside_the_list_is_refused_even_if_the_model_asks_for_it(monkeypatch):
    ran = []
    monkeypatch.setattr('agent.loop.run_skill', lambda *args: ran.append(args))
    outside = SimpleNamespace(type='tool_use', id='call_1', name='web_search', input={'query': 'x'})
    client = FakeClient(('tool_use', [outside]), ('end_turn', [text('I cannot search.')]))

    run_agent('Search', client=client, verbose=False, tools=['get_current_time'])

    # web_search is a real skill, but it is not this agent's, so it never ran.
    assert ran == []
    result = client.sent[1]['messages'][-1]['content'][0]
    assert result['is_error'] is True
    assert 'You do not have a tool called "web_search"' in result['content']
    assert 'get_current_time' in result['content']


def test_a_tool_inside_the_list_still_runs():
    client = FakeClient(('tool_use', [tool_use('UTC')]), ('end_turn', [text('Done.')]))

    run_agent('Time?', client=client, verbose=False, tools=['get_current_time'])

    assert client.sent[1]['messages'][-1]['content'][0]['is_error'] is False


def test_an_agent_can_have_its_own_instructions():
    client = FakeClient(('end_turn', [text('Done.')]))

    run_agent('Hi', client=client, verbose=False, system='You only record runs.')

    assert client.sent[0]['system'] == 'You only record runs.'


def test_without_instructions_the_research_prompt_is_used_as_before():
    client = FakeClient(('end_turn', [text('Done.')]))

    run_agent('Hi', client=client, verbose=False)

    assert client.sent[0]['system'].startswith('You are a research agent.')
