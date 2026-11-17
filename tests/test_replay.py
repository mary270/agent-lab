"""Tests for transcripts, replay, the broken-tool exercise and the cost table (week 5a).

A fake model and a tiny MCP server, as in test_supervisor.py. The live results need a real
model: run broken_tool_demo.py and cost_table.py.
"""

import json
from datetime import datetime, timezone

import pytest

import broken_tool_demo
import cost_table
import replay
from agent import hooks, supervisor, tracing, transcripts
from agent.loop import run_agent
from agent.mcp_bridge import confirm_writes, connect_mcp
from agent.registry import SKILLS, run_skill
from agent.supervisor import build_workers, run_supervisor
from tests.test_loop import FakeClient, text, tool_use
from tests.test_supervisor import DONE, ROUTE_TO_RESEARCH, ROUTE_TO_RUNBOARD, call, done, fake_runboard
from tests.test_tracing import ClientWithUsage


@pytest.fixture
def runboard():
    return fake_runboard()


@pytest.fixture
def connection(runboard):
    with connect_mcp('runboard', runboard) as connected:
        yield connected


@pytest.fixture
def workers(connection):
    return build_workers(connection)


def clock_run(*replies):
    """A traced research request whose worker calls the clock. Returns (trace, saved transcript)."""
    client = FakeClient(call('route', ROUTE_TO_RESEARCH), *replies)
    with connect_mcp('runboard', fake_runboard()) as connection:
        with tracing.start_trace('Time in Tokyo?') as trace:
            run_supervisor('Time in Tokyo?', build_workers(connection), client=client, verbose=False)
    return trace, transcripts.load(transcripts.path_for(trace.trace_id, 'research'))


TWO_STEPS = (
    ('tool_use', [tool_use('Asia/Tokyo')]),
    ('tool_use', [tool_use('Europe/London', call_id='call_2')]),
    done('Tokyo is 9 hours ahead.'),
    call('report', DONE, call_id='call_3'),
)


# Transcripts


def test_a_traced_worker_saves_its_conversation_with_instructions_and_tool_definitions():
    trace, transcript = clock_run(*TWO_STEPS)

    assert (transcript['trace_id'], transcript['agent']) == (trace.trace_id, 'research')
    assert transcript['system'].startswith('You are the research worker.')
    assert [tool['name'] for tool in transcript['tools']] == ['web_search', 'read_file', 'get_current_time']
    assert 'input_schema' in transcript['tools'][0]  # whole definitions, so a replay needs no registry
    assert [message['role'] for message in transcript['messages']] == ['user', 'assistant', 'user', 'assistant', 'user', 'assistant']
    assert transcript['messages'][1]['content'][0] == {
        'type': 'tool_use', 'id': 'call_1', 'name': 'get_current_time', 'input': {'timezone': 'Asia/Tokyo'},
    }  # fmt: skip


def test_no_transcript_is_saved_outside_a_traced_request():
    client = FakeClient(('tool_use', [tool_use('UTC')]), ('end_turn', [text('Done.')]))

    run_agent('Time?', client=client, verbose=False)

    assert transcripts.all_transcripts() == []


def test_a_transcript_keeps_long_tool_results_whole_but_not_secrets():
    with tracing.start_trace('x'), tracing.agent_span('research'):
        path = transcripts.save_if_tracing(
            'system',
            [],
            [
                {'role': 'user', 'content': 'my key is rb_a1b2c3d4e5f6g7h8'},
                {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'c', 'content': 'x' * 5000, 'is_error': False}]},
            ],
        )

    saved = transcripts.load(path)['messages']
    assert saved[0]['content'] == 'my key is [redacted]'
    assert len(saved[1]['content'][0]['content']) == 5000


def test_saved_messages_load_back_into_the_shape_the_model_clients_expect():
    _, transcript = clock_run(*TWO_STEPS)

    messages = transcripts.as_messages(transcript['messages'])

    assert messages[1]['content'][0].name == 'get_current_time'  # the model's block is an object again
    assert messages[2]['content'][0]['type'] == 'tool_result'  # a tool result stays a dict


def test_a_transcript_is_found_by_the_start_of_its_name():
    trace, _ = clock_run(*TWO_STEPS)

    assert transcripts.find(trace.trace_id[:8]) == transcripts.path_for(trace.trace_id, 'research')
    assert transcripts.find('no-such-trace') is None


# Replay


def test_the_steps_are_the_turns_where_the_model_asked_for_a_tool():
    _, transcript = clock_run(*TWO_STEPS)

    described = replay.describe_steps(transcript)

    assert replay.tool_steps(transcript['messages']) == [1, 3]
    assert "step 1: get_current_time({'timezone': 'Asia/Tokyo'})" in described
    assert "step 2: get_current_time({'timezone': 'Europe/London'})" in described


def test_a_replay_stops_after_the_chosen_step_and_keeps_the_recorded_result():
    _, transcript = clock_run(*TWO_STEPS)

    messages = replay.messages_for_replay(transcript, step=1)

    assert len(messages) == 3  # the task, the model's first tool call, its result
    assert messages[-1] == transcript['messages'][2]


def test_a_replay_can_put_a_chosen_result_in_place_of_the_recorded_one():
    _, transcript = clock_run(*TWO_STEPS)

    result = replay.messages_for_replay(transcript, step=1, result='Service down', is_error=True)[-1]['content'][0]

    assert (result['content'], result['is_error'], result['tool_use_id']) == ('Service down', True, 'call_1')
    assert transcript['messages'][2]['content'][0]['content'] != 'Service down'  # the saved file is not changed


def test_a_step_that_does_not_exist_is_refused_with_the_valid_range():
    _, transcript = clock_run(*TWO_STEPS)

    with pytest.raises(ValueError, match='Choose a step from 1 to 2'):
        replay.messages_for_replay(transcript, step=3)


def test_replay_makes_one_model_call_with_the_saved_instructions_and_tools_and_runs_no_tool(monkeypatch):
    _, transcript = clock_run(*TWO_STEPS)
    ran = []
    monkeypatch.setattr('agent.loop.run_skill', lambda *args: ran.append(args))
    client = FakeClient(done('It is 9 pm in Tokyo.'))

    move = replay.replay(transcript, 1, client, result='Monday 21:00 (JST)')

    assert move == ('text', 'It is 9 pm in Tokyo.')
    assert len(client.sent) == 1 and ran == []
    sent = client.sent[0]
    assert sent['system'] == transcript['system'] and sent['tools'] == transcript['tools']
    assert sent['messages'][-1]['content'][0]['content'] == 'Monday 21:00 (JST)'


def test_replay_reports_when_the_model_asks_for_another_tool():
    _, transcript = clock_run(*TWO_STEPS)
    client = FakeClient(('tool_use', [tool_use('UTC', call_id='call_9')]))

    move = replay.replay(transcript, 1, client)

    assert move == ('tool', 'get_current_time', {'timezone': 'UTC'})
    assert 'asks for another tool' in replay.describe_move(move)


# The broken-tool exercise


def test_the_broken_tool_fails_on_the_argument_its_definition_still_asks_for():
    with broken_tool_demo.wrong_argument_name('get_current_time'):
        output, is_error = run_skill('get_current_time', {'timezone': 'Asia/Tokyo'})
        definition = SKILLS['get_current_time'].definition()

    assert is_error is True and "unexpected keyword argument 'timezone'" in output
    assert definition['input_schema']['required'] == ['timezone']  # the model is still told "timezone"


def test_the_tool_works_again_after_the_exercise():
    with broken_tool_demo.wrong_argument_name('get_current_time'):
        pass

    assert run_skill('get_current_time', {'timezone': 'Asia/Tokyo'})[1] is False


def test_the_trace_points_at_the_broken_tool_and_a_replay_clears_the_model():
    with broken_tool_demo.wrong_argument_name('get_current_time'):
        trace, transcript = clock_run(
            ('tool_use', [tool_use('Asia/Tokyo')]),
            done('I could not get the time.'),
            call('report', {'status': 'failed', 'summary': 'The clock tool failed.'}, call_id='call_3'),
        )

    failed = broken_tool_demo.failed_tool_spans(trace.spans)
    assert [span.attributes['gen_ai.tool.name'] for span in failed] == ['get_current_time']
    assert failed[0].attributes['gen_ai.agent.name'] == 'research'
    assert "unexpected keyword argument 'timezone'" in failed[0].attributes['error.message']
    # With a good result in place of the error, the model answers: the tool was at fault.
    move = replay.replay(transcript, 1, FakeClient(done('It is 9:30 pm in Tokyo.')), result=broken_tool_demo.GOOD_RESULT)
    assert move == ('text', 'It is 9:30 pm in Tokyo.')


# The cost table


def test_one_request_is_measured_per_agent_from_its_trace(workers):
    client = ClientWithUsage(
        call('route', ROUTE_TO_RUNBOARD),
        call('mcp__runboard__create_run', {'name': 'mlp-64', 'accuracy': 97.5}, call_id='call_2'),
        done('Saved run 61.'),
        call('report', DONE, call_id='call_3'),
    )

    row = cost_table.measure({'id': 'runboard-write', 'expected': 'runboard', 'request': 'Record my run.'}, workers, client)

    assert (row['routed_to'], row['status'], row['tool_calls']) == ('runboard', 'done', 1)
    assert row['supervisor'] == {'calls': 1, 'input_tokens': 100, 'output_tokens': 10}
    assert row['worker'] == {'calls': 3, 'input_tokens': 300, 'output_tokens': 30}
    assert len(row['trace_id']) == 32


def test_a_request_that_crashes_is_a_row_not_the_end_of_the_table(workers):
    bad = {**ROUTE_TO_RUNBOARD, 'worker': 'billing'}
    client = ClientWithUsage(call('route', bad), call('route', bad))

    row = cost_table.measure({'id': 'x', 'expected': 'runboard', 'request': 'Record my run.'}, workers, client)

    assert row['routed_to'] is None and row['status'].startswith('crashed')
    assert row['supervisor']['calls'] == 2  # the two failed routing tries still cost tokens


def test_the_cost_table_never_writes_to_runboard(connection, runboard):
    refuse = confirm_writes(connection, ask=lambda question: 'n')
    workers = build_workers(connection, extra_runboard_hooks=[refuse])
    client = ClientWithUsage(
        call('route', ROUTE_TO_RUNBOARD),
        call('mcp__runboard__create_run', {'name': 'mlp-64', 'accuracy': 97.5}, call_id='call_2'),
        done('Not saved.'),
        call('report', {'status': 'needs_user', 'summary': 'Refused.'}, call_id='call_3'),
    )

    row = cost_table.measure({'id': 'x', 'expected': 'runboard', 'request': 'Record my run.'}, workers, client)

    assert runboard.saved == [] and row['status'] == 'needs_user'


def test_the_table_totals_the_tokens_and_gives_the_supervisors_share():
    rows = [
        {
            'id': 'a', 'routed_to': 'runboard', 'status': 'done', 'tool_calls': 1,
            'supervisor': {'calls': 1, 'input_tokens': 400, 'output_tokens': 100},
            'worker': {'calls': 3, 'input_tokens': 1300, 'output_tokens': 200},
        },
        {
            'id': 'b', 'routed_to': 'research', 'status': 'done', 'tool_calls': 2,
            'supervisor': {'calls': 1, 'input_tokens': 400, 'output_tokens': 100},
            'worker': {'calls': 4, 'input_tokens': 2300, 'output_tokens': 200},
        },
    ]  # fmt: skip

    printed = cost_table.table(rows)

    assert 'TOTAL' in printed and '5000' in printed  # 1,000 for the supervisor and 4,000 for the workers
    assert 'The supervisor used 20% of the tokens.' in printed


def test_an_ordinary_cost_run_does_not_replace_the_committed_table():
    path = cost_table.results_path(save=False, now=datetime(2026, 11, 16, 13, 0, 0, tzinfo=timezone.utc))

    assert path.name == 'cost-20261116-130000.json' and path.parent.name == 'runs'
    assert cost_table.results_path(save=True) == cost_table.TABLE_FILE


def test_every_span_of_a_measured_request_is_in_the_trace_file(workers):
    client = ClientWithUsage(call('route', ROUTE_TO_RESEARCH), done('Kingma and Ba.'), call('report', DONE))

    row = cost_table.measure({'id': 'x', 'expected': 'research', 'request': 'Who made Adam?'}, workers, client)

    saved = [json.loads(line) for line in tracing.TRACE_FILE.read_text(encoding='utf-8').splitlines()]
    assert {span['trace_id'] for span in saved} == {row['trace_id']}


# The search budget (found by the cost table: two requests searched seven times and never answered)


def test_a_tool_is_allowed_its_budget_of_calls_and_then_refused_with_what_to_do_next():
    hook = hooks.call_budget({'web_search': 2})

    assert [hook('web_search', {}) for _ in range(2)] == [None, None]
    refusal = hook('web_search', {})
    assert refusal.startswith('Blocked: you have used all 2 web_search calls')
    assert 'Write your answer now' in refusal and 'could not confirm' in refusal


def test_a_budget_only_limits_the_tools_it_names():
    hook = hooks.call_budget({'web_search': 1})
    hook('web_search', {})

    assert hook('get_current_time', {}) is None
    assert hook('web_search', {}) is not None


def test_every_budget_hook_starts_with_a_full_budget():
    first, second = hooks.call_budget({'web_search': 1}), hooks.call_budget({'web_search': 1})
    first('web_search', {})

    assert first('web_search', {}) is not None
    assert second('web_search', {}) is None


def searches(count):
    """The model asking for `count` web searches in a row, then writing its answer and its report."""
    asks = [call('web_search', {'query': f'query {number}'}, call_id=f'call_{number}') for number in range(2, count + 2)]
    return [*asks, done('Kingma and Ba, 2014.'), call('report', DONE, call_id='call_report')]


def run_research(workers, *replies):
    client = FakeClient(call('route', ROUTE_TO_RESEARCH), *replies)
    with tracing.start_trace('Who made Adam?') as trace:
        run_supervisor('Who made Adam?', workers, client=client, verbose=False)
    return client, trace


def test_the_research_worker_gets_a_search_budget_and_is_told_the_number(workers):
    research = workers['research']

    assert research.tool_budgets == {'web_search': supervisor.SEARCH_BUDGET}
    assert f'at most {supervisor.SEARCH_BUDGET} web searches' in research.system
    assert workers['runboard'].tool_budgets == {}


def test_a_search_past_the_budget_never_runs_and_the_model_is_told_to_answer(workers, monkeypatch):
    ran = []
    monkeypatch.setattr('agent.loop.run_skill', lambda name, arguments: ran.append(name) or ('result', False))
    budget = supervisor.SEARCH_BUDGET

    client, trace = run_research(workers, *searches(budget + 1))

    assert ran.count('web_search') == budget  # the extra search was refused before it ran
    # sent[0] is the routing call. sent[k + 1] is the worker's call that follows search number k.
    refusal = client.sent[budget + 2]['messages'][-1]['content'][0]
    assert refusal['is_error'] is True and 'Write your answer now' in refusal['content']
    blocked = [span for span in trace.spans if span.attributes.get('tool.blocked')]
    assert len(blocked) == 1 and blocked[0].attributes['gen_ai.agent.name'] == 'research'


def test_a_worker_within_its_budget_is_not_touched(workers, monkeypatch):
    monkeypatch.setattr('agent.loop.run_skill', lambda name, arguments: ('result', False))

    _, trace = run_research(workers, *searches(supervisor.SEARCH_BUDGET))

    assert not [span for span in trace.spans if span.attributes.get('tool.blocked')]


def test_the_next_task_gets_a_full_budget_again(workers, monkeypatch):
    monkeypatch.setattr('agent.loop.run_skill', lambda name, arguments: ('result', False))

    for _ in range(2):
        _, trace = run_research(workers, *searches(supervisor.SEARCH_BUDGET))
        assert not [span for span in trace.spans if span.attributes.get('tool.blocked')]


# Choosing cases for the cost table


def test_the_cost_table_can_run_only_the_cases_named():
    assert [case['id'] for case in cost_table.select_cases(['tricky', 'research-web'])] == ['tricky', 'research-web']
    assert len(cost_table.select_cases(None)) == 5


def test_an_unknown_case_is_refused_and_the_valid_ones_are_listed():
    with pytest.raises(ValueError, match='Unknown case: research-wb.*research-web'):
        cost_table.select_cases(['research-wb'])
