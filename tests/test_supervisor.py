"""Tests for the contracts and the supervisor (week 5a).

A fake client stands in for the model, and a tiny MCP server built in the test stands in for
RunBoard, so nothing needs a key, a network or a real run.
"""

import json
from types import SimpleNamespace

import pytest
from mcp.server import MCPServer
from pydantic import ValidationError

from agent import hooks
from agent.contracts import RouteDecision, StructuredOutputError, WorkerResult, ask_structured
from agent.loop import MAX_STEPS
from agent.mcp_bridge import confirm_writes, connect_mcp
from agent.supervisor import RESEARCH_TOOLS, build_workers, route, run_supervisor, supervisor_system
from tests.test_loop import FakeClient, text

ROUTE_TO_RUNBOARD = {
    'worker': 'runboard',
    'instructions': 'Record a run named mlp-64 in the project Digits baseline with accuracy 97.5.',
    'success_criteria': 'RunBoard returns the id of the saved run.',
}
ROUTE_TO_RESEARCH = {
    'worker': 'research',
    'instructions': 'Find out who introduced the Adam optimizer and in which paper.',
    'success_criteria': 'The answer names the authors and the paper, with a source URL.',
}
DONE = {'status': 'done', 'summary': 'Saved run 61.', 'artifacts': ['http://runboard.test/runs/61/']}


def call(name, arguments, call_id='call_1'):
    """The model calling a tool. route and report are tools too: that is how it answers in a known shape."""
    return ('tool_use', [SimpleNamespace(type='tool_use', id=call_id, name=name, input=arguments)])


def done(value):
    return ('end_turn', [text(value)])


def fake_runboard():
    """An MCP server with one writing tool, like RunBoard's create_run."""
    server = MCPServer('runboard')
    saved = []

    @server.tool()
    def create_run(name: str, accuracy: float) -> str:
        """Record one training run."""
        saved.append(name)
        return f'Saved run 61: {name}, accuracy {accuracy}.'

    server.saved = saved
    return server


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


# The contracts


def test_a_route_decision_must_name_a_real_worker():
    with pytest.raises(ValidationError):
        RouteDecision(worker='billing', instructions='Do something useful.', success_criteria='It is done.')


def test_a_route_decision_needs_real_instructions():
    with pytest.raises(ValidationError):
        RouteDecision(worker='research', instructions='', success_criteria='It is done.')


def test_a_worker_result_has_one_of_three_statuses():
    assert WorkerResult(status='done', summary='Saved.').artifacts == []
    with pytest.raises(ValidationError):
        WorkerResult(status='maybe', summary='Saved.')


# ask_structured: forcing and validating the model's answer


def test_the_model_is_forced_to_call_a_tool_with_the_contracts_schema():
    client = FakeClient(call('route', ROUTE_TO_RESEARCH))

    decision = ask_structured(client, 'a-model', RouteDecision, 'route', 'system', 'Who made Adam?')

    assert decision == RouteDecision(**ROUTE_TO_RESEARCH)
    sent = client.sent[0]
    assert sent['tool_choice'] == {'type': 'tool', 'name': 'route'}
    assert sent['tools'][0]['input_schema']['properties']['worker']['enum'] == ['runboard', 'research']


def test_an_invalid_answer_is_sent_back_with_the_reason_and_retried_once():
    client = FakeClient(
        call('route', {**ROUTE_TO_RESEARCH, 'worker': 'billing'}),
        call('route', ROUTE_TO_RESEARCH, call_id='call_2'),
    )

    decision = ask_structured(client, 'a-model', RouteDecision, 'route', 'system', 'Who made Adam?')

    assert decision.worker == 'research'
    correction = client.sent[1]['messages'][-1]['content'][0]
    assert correction['type'] == 'tool_result' and correction['tool_use_id'] == 'call_1'
    assert correction['is_error'] is True
    assert 'worker' in correction['content'] and 'Call route again' in correction['content']


def test_two_invalid_answers_raise_instead_of_passing_bad_data_on():
    bad = {**ROUTE_TO_RESEARCH, 'worker': 'billing'}
    client = FakeClient(call('route', bad), call('route', bad))

    with pytest.raises(StructuredOutputError, match='No valid RouteDecision after 2 tries'):
        ask_structured(client, 'a-model', RouteDecision, 'route', 'system', 'Who made Adam?')

    assert len(client.sent) == 2  # one try and one retry, no more


def test_a_text_answer_instead_of_the_tool_is_also_retried():
    client = FakeClient(done('I think research.'), call('route', ROUTE_TO_RESEARCH))

    decision = ask_structured(client, 'a-model', RouteDecision, 'route', 'system', 'Who made Adam?')

    assert decision.worker == 'research'
    assert 'Call the route tool' in client.sent[1]['messages'][-1]['content']


# The workers


def test_each_worker_has_only_its_own_tools(workers):
    assert workers['runboard'].tools == ('mcp__runboard__create_run',)
    assert workers['research'].tools == tuple(RESEARCH_TOOLS)
    assert not set(workers['runboard'].tools) & set(workers['research'].tools)


def test_the_supervisor_is_told_what_each_worker_does(workers):
    system = supervisor_system(workers)

    assert '- runboard: Works with RunBoard' in system
    assert '- research: Finds and explains public information' in system
    assert 'sees only your instructions' in system


# Routing and running


def test_route_returns_the_supervisors_decision(workers):
    client = FakeClient(call('route', ROUTE_TO_RUNBOARD))

    decision = route('Record my run mlp-64, 97.5 accuracy, in Digits baseline.', workers, client)

    assert decision.worker == 'runboard'
    assert 'Record my run mlp-64' in client.sent[0]['messages'][0]['content']
    assert client.sent[0]['system'] == supervisor_system(workers)


def test_a_runboard_request_goes_to_the_runboard_worker_and_comes_back_as_a_result(workers, runboard):
    client = FakeClient(
        call('route', ROUTE_TO_RUNBOARD),
        call('mcp__runboard__create_run', {'name': 'mlp-64', 'accuracy': 97.5}, call_id='call_2'),
        done('Saved run 61.'),
        call('report', DONE, call_id='call_3'),
    )

    decision, result = run_supervisor('Record my run.', workers, client=client, verbose=False)

    assert decision.worker == 'runboard'
    assert result == WorkerResult(**DONE)
    assert runboard.saved == ['mlp-64']
    # The worker's model call was sent the worker's tools and instructions, not the supervisor's.
    worker_call = client.sent[1]
    assert [tool['name'] for tool in worker_call['tools']] == ['mcp__runboard__create_run']
    assert worker_call['system'].startswith('You are the RunBoard worker.')


def test_the_worker_gets_the_supervisors_instructions_not_the_users_words(workers):
    client = FakeClient(call('route', ROUTE_TO_RESEARCH), done('Kingma and Ba.'), call('report', DONE))

    run_supervisor('adam??', workers, client=client, verbose=False)

    task = client.sent[1]['messages'][0]['content']
    assert task.startswith(ROUTE_TO_RESEARCH['instructions'])
    assert ROUTE_TO_RESEARCH['success_criteria'] in task
    assert 'adam??' not in task


def test_a_worker_cannot_use_the_other_workers_tools(workers, runboard):
    # The research worker's model asks for the RunBoard tool anyway.
    client = FakeClient(
        call('route', ROUTE_TO_RESEARCH),
        call('mcp__runboard__create_run', {'name': 'sneaky', 'accuracy': 99}, call_id='call_2'),
        done('I could not do that.'),
        call('report', {'status': 'failed', 'summary': 'No such tool.'}, call_id='call_3'),
    )

    _, result = run_supervisor('Who made Adam?', workers, client=client, verbose=False)

    assert runboard.saved == []  # nothing was written
    refusal = client.sent[2]['messages'][-1]['content'][0]
    assert refusal['is_error'] is True and 'You do not have a tool called' in refusal['content']
    assert result.status == 'failed'


def test_the_report_is_written_from_the_answer_and_the_tool_outcomes(workers):
    client = FakeClient(
        call('route', ROUTE_TO_RUNBOARD),
        call('mcp__runboard__create_run', {'name': 'mlp-64', 'accuracy': 97.5}, call_id='call_2'),
        done('Saved run 61.'),
        call('report', DONE, call_id='call_3'),
    )

    run_supervisor('Record my run.', workers, client=client, verbose=False)

    report_prompt = client.sent[3]['messages'][0]['content']
    assert '- mcp__runboard__create_run: ok' in report_prompt
    assert 'Your final answer was:\nSaved run 61.' in report_prompt
    assert client.sent[3]['tool_choice'] == {'type': 'tool', 'name': 'report'}


def test_a_worker_that_hits_max_steps_fails_without_another_model_call(workers):
    # After the route, FakeClient asks for the clock tool on every turn, for ever.
    client = FakeClient(call('route', ROUTE_TO_RESEARCH))

    _, result = run_supervisor('Time?', workers, client=client, verbose=False)

    assert result.status == 'failed' and 'MAX_STEPS' in result.summary
    assert len(client.sent) == 1 + MAX_STEPS  # the route and the worker's steps, with no report call


def test_a_report_that_never_validates_keeps_the_answer_and_asks_for_a_person(workers):
    bad = {'status': 'maybe', 'summary': 'x'}
    client = FakeClient(
        call('route', ROUTE_TO_RESEARCH), done('Kingma and Ba, 2014.'), call('report', bad), call('report', bad)
    )

    _, result = run_supervisor('Who made Adam?', workers, client=client, verbose=False)

    assert result.status == 'needs_user'
    assert 'Kingma and Ba, 2014.' in result.summary


def test_only_the_runboard_worker_asks_before_writing_and_a_no_blocks_it(connection, runboard):
    asked = []

    def ask(question):
        asked.append(question)
        return 'n'

    workers = build_workers(connection, extra_runboard_hooks=[confirm_writes(connection, ask=ask)])
    client = FakeClient(
        call('route', ROUTE_TO_RUNBOARD),
        call('mcp__runboard__create_run', {'name': 'mlp-64', 'accuracy': 97.5}, call_id='call_2'),
        done('The user did not allow it.'),
        call('report', {'status': 'needs_user', 'summary': 'The user refused the save.'}, call_id='call_3'),
    )

    _, result = run_supervisor('Record my run.', workers, client=client, verbose=False)

    assert len(asked) == 1
    assert runboard.saved == []
    assert result.status == 'needs_user'
    assert '- mcp__runboard__create_run: blocked' in client.sent[3]['messages'][0]['content']
    assert len(workers['research'].pre_hooks) < len(workers['runboard'].pre_hooks)


def test_every_worker_tool_call_is_still_logged_by_the_week_4_hook(workers):
    client = FakeClient(
        call('route', ROUTE_TO_RUNBOARD),
        call('mcp__runboard__create_run', {'name': 'mlp-64', 'accuracy': 97.5}, call_id='call_2'),
        done('Saved run 61.'),
        call('report', DONE, call_id='call_3'),
    )

    run_supervisor('Record my run.', workers, client=client, verbose=False)

    line = json.loads(hooks.LOG_FILE.read_text(encoding='utf-8').splitlines()[-1])
    assert (line['tool'], line['status']) == ('mcp__runboard__create_run', 'ok')
