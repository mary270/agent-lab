"""Tests for tracing (week 5a). A fake model and a tiny MCP server, as in test_supervisor.py."""

import json
from types import SimpleNamespace

import pytest

import trace_view
from agent import hooks, tracing
from agent.loop import run_agent
from agent.mcp_bridge import confirm_writes, connect_mcp
from agent.supervisor import build_workers, run_supervisor
from tests.test_loop import FakeClient, text, tool_use
from tests.test_supervisor import DONE, ROUTE_TO_RESEARCH, ROUTE_TO_RUNBOARD, call, done, fake_runboard


class ClientWithUsage(FakeClient):
    """A fake model that also reports token counts, like a real one."""

    model = 'fake-model'

    def create(self, **kwargs):
        response = super().create(**kwargs)
        response.usage = SimpleNamespace(input_tokens=100, output_tokens=10)
        return response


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


def traced_runboard_request(workers):
    """One whole supervised request, traced. Returns the Trace."""
    client = ClientWithUsage(
        call('route', ROUTE_TO_RUNBOARD),
        call('mcp__runboard__create_run', {'name': 'mlp-64', 'accuracy': 97.5}, call_id='call_2'),
        done('Saved run 61.'),
        call('report', DONE, call_id='call_3'),
    )
    with tracing.start_trace('Record my run.') as trace:
        run_supervisor('Record my run.', workers, client=client, verbose=False)
    return trace


def by_name(trace):
    return {span.name: span for span in trace.spans}


# Spans


def test_nothing_is_traced_outside_a_trace():
    with tracing.span('chat', 'llm') as current:
        assert current is None

    assert not tracing.TRACE_FILE.exists()
    assert tracing.current_trace_id() is None


def test_a_span_is_a_child_of_the_span_it_runs_inside():
    with tracing.start_trace('Hello') as trace:
        with tracing.agent_span('supervisor') as outer:
            with tracing.span('chat', 'llm') as inner:
                pass

    assert inner.parent_id == outer.span_id
    assert outer.parent_id == trace.spans[-1].span_id  # the request span finishes last
    assert {span.trace_id for span in trace.spans} == {trace.trace_id}
    assert len({span.span_id for span in trace.spans}) == 3


def test_the_agents_name_is_passed_down_to_the_spans_inside_it():
    with tracing.start_trace('Hello'):
        with tracing.agent_span('research'):
            with tracing.span('chat', 'llm') as inner:
                assert tracing.current_agent() == 'research'

    assert inner.attributes['gen_ai.agent.name'] == 'research'


def test_an_exception_marks_the_span_as_an_error_and_is_still_raised():
    with pytest.raises(RuntimeError):
        with tracing.start_trace('Hello') as trace:
            with tracing.span('chat', 'llm'):
                raise RuntimeError('Groq answered 500')

    failed = trace.spans[0]
    assert (failed.status, failed.attributes['error.type']) == ('error', 'RuntimeError')


def test_every_finished_span_is_one_json_line_in_the_file():
    with tracing.start_trace('Hello') as trace:
        with tracing.span('chat', 'llm'):
            pass

    lines = [json.loads(line) for line in tracing.TRACE_FILE.read_text(encoding='utf-8').splitlines()]
    assert [line['name'] for line in lines] == ['chat', 'request']
    assert lines[0]['trace_id'] == trace.trace_id
    assert set(lines[0]) == {
        'trace_id', 'span_id', 'parent_id', 'name', 'kind', 'start_time', 'duration_ms', 'status', 'attributes',
    }  # fmt: skip


def test_a_trace_started_inside_another_joins_it():
    with tracing.start_trace('Outer') as outer:
        with tracing.start_trace('Inner') as inner:
            assert inner is outer


# Redaction


def test_secrets_are_removed_by_argument_name_and_by_how_the_value_looks():
    arguments = {
        'api_key': 'abc123',
        'Authorization': 'Bearer xyz',
        'note': 'my key is rb_a1b2c3d4e5f6g7h8 ok',
        'query': 'Adam optimizer',
        'nested': {'password': 'hunter2', 'count': 3},
    }

    assert tracing.redact(arguments) == {
        'api_key': '[redacted]',
        'Authorization': '[redacted]',
        'note': 'my key is [redacted] ok',
        'query': 'Adam optimizer',
        'nested': {'password': '[redacted]', 'count': 3},
    }


def test_long_values_are_cut_so_a_span_cannot_hold_a_whole_file():
    cut = tracing.redact({'text': 'x' * 5000})['text']

    assert len(cut) < 300 and cut.endswith('(5000 characters)')


# One supervised request


def test_one_request_is_one_tree_supervisor_then_worker_then_tool(workers):
    trace = traced_runboard_request(workers)

    # The part before the two spaces is the name with its indent. Durations differ per run.
    shape = [line.split('  (')[0] for line in tracing.tree(trace.spans).splitlines()]
    assert shape == [
        'request',
        '  invoke_agent supervisor',
        '    chat',  # the routing call
        '    invoke_agent runboard',
        '      chat',
        '      execute_tool mcp__runboard__create_run',
        '      chat',
        '      chat',  # the report
    ]
    spans = by_name(trace)
    supervisor, worker = spans['invoke_agent supervisor'], spans['invoke_agent runboard']
    tool = spans['execute_tool mcp__runboard__create_run']
    assert supervisor.parent_id == spans['request'].span_id
    assert worker.parent_id == supervisor.span_id
    assert tool.parent_id == worker.span_id


def test_every_tool_call_appears_exactly_once_with_its_details(workers):
    trace = traced_runboard_request(workers)

    tools = [span for span in trace.spans if span.kind == 'tool']
    assert len(tools) == 1
    tool = tools[0]
    assert tool.attributes['gen_ai.tool.name'] == 'mcp__runboard__create_run'
    assert tool.attributes['gen_ai.agent.name'] == 'runboard'
    assert tool.attributes['gen_ai.tool.call.arguments'] == {'name': 'mlp-64', 'accuracy': 97.5}
    assert tool.attributes['tool.result.size'] == len('Saved run 61: mlp-64, accuracy 97.5.')
    assert tool.status == 'ok' and tool.duration_ms >= 0


def test_every_model_call_is_a_span_with_tokens_and_its_agent(workers):
    trace = traced_runboard_request(workers)

    calls = sorted((span for span in trace.spans if span.kind == 'llm'), key=lambda span: span.start_time)
    assert [span.attributes['gen_ai.agent.name'] for span in calls] == ['supervisor', 'runboard', 'runboard', 'runboard']
    assert all(span.attributes['gen_ai.usage.input_tokens'] == 100 for span in calls)
    assert calls[0].attributes['gen_ai.request.model'] == 'fake-model'
    assert calls[0].attributes['llm.tools_sent'] == 1  # the supervisor is sent only the route tool


def test_tokens_are_added_up_per_agent(workers):
    trace = traced_runboard_request(workers)

    assert tracing.tokens_by_agent(trace.spans) == {
        'supervisor': {'calls': 1, 'input_tokens': 100, 'output_tokens': 10},
        'runboard': {'calls': 3, 'input_tokens': 300, 'output_tokens': 30},
    }


def test_a_failed_tool_is_an_error_span_even_though_it_did_not_raise(workers):
    client = ClientWithUsage(
        call('route', ROUTE_TO_RESEARCH),
        call('read_file', {'path': 'missing.txt'}, call_id='call_2'),
        done('I could not read it.'),
        call('report', {'status': 'failed', 'summary': 'The file is missing.'}, call_id='call_3'),
    )
    with tracing.start_trace('Read missing.txt') as trace:
        run_supervisor('Read missing.txt', workers, client=client, verbose=False)

    tool = by_name(trace)['execute_tool read_file']
    assert tool.status == 'error'
    assert tool.attributes['error.message']
    assert tool.attributes['tool.blocked'] is False


def test_a_call_the_user_refused_is_marked_blocked(connection, runboard):
    workers = build_workers(connection, extra_runboard_hooks=[confirm_writes(connection, ask=lambda question: 'n')])
    client = ClientWithUsage(
        call('route', ROUTE_TO_RUNBOARD),
        call('mcp__runboard__create_run', {'name': 'mlp-64', 'accuracy': 97.5}, call_id='call_2'),
        done('Not saved.'),
        call('report', {'status': 'needs_user', 'summary': 'The user refused.'}, call_id='call_3'),
    )
    with tracing.start_trace('Record my run.') as trace:
        run_supervisor('Record my run.', workers, client=client, verbose=False)

    tool = by_name(trace)['execute_tool mcp__runboard__create_run']
    assert tool.attributes['tool.blocked'] is True and tool.status == 'error'
    assert runboard.saved == []


def test_run_supervisor_traces_itself_when_the_caller_did_not_start_a_trace(workers):
    client = ClientWithUsage(call('route', ROUTE_TO_RESEARCH), done('Kingma and Ba.'), call('report', DONE))

    run_supervisor('Who made Adam?', workers, client=client, verbose=False)

    names = [span['name'] for span in tracing.read_spans()]
    assert 'request' in names and 'invoke_agent supervisor' in names and 'invoke_agent research' in names


# The week 4 pieces still work


def test_the_week_4_tool_log_gains_the_trace_id_and_the_agent(workers):
    trace = traced_runboard_request(workers)

    line = json.loads(hooks.LOG_FILE.read_text(encoding='utf-8').splitlines()[-1])
    assert (line['trace_id'], line['agent']) == (trace.trace_id, 'runboard')


def test_the_single_agent_outside_a_trace_logs_as_before_and_writes_no_trace():
    client = FakeClient(('tool_use', [tool_use('UTC')]), ('end_turn', [text('Done.')]))

    run_agent('Time?', client=client, verbose=False)

    line = json.loads(hooks.LOG_FILE.read_text(encoding='utf-8').splitlines()[-1])
    assert 'trace_id' not in line
    assert not tracing.TRACE_FILE.exists()


# Reading traces back


def test_read_spans_returns_the_latest_trace_or_the_one_asked_for(workers):
    first = traced_runboard_request(workers)
    with tracing.start_trace('Second') as second:
        pass

    assert {span['trace_id'] for span in tracing.read_spans()} == {second.trace_id}
    assert len(tracing.read_spans(first.trace_id)) == len(first.spans)


def test_the_viewer_shows_the_request_the_tree_and_the_tokens(workers):
    trace = traced_runboard_request(workers)

    shown = trace_view.show(trace_view.find(trace.trace_id[:8]))

    assert f'Trace {trace.trace_id}' in shown and 'Request: Record my run.' in shown
    assert '      execute_tool mcp__runboard__create_run' in shown
    assert 'runboard    3 model calls, 300 in + 30 out tokens' in shown


def test_the_viewer_lists_every_trace_and_says_when_there_is_none(workers):
    assert trace_view.show() == 'No trace found. Run supervisor_demo.py first.'

    trace = traced_runboard_request(workers)

    assert [(trace_id, request) for trace_id, _, request in trace_view.all_traces()] == [
        (trace.trace_id, 'Record my run.')
    ]
