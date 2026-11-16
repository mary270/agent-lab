"""Tests for the routing eval's own logic (week 5a). The real scores need a real model: run routing_eval.py.

A fake client stands in for the model and a tiny MCP server for RunBoard, as in test_supervisor.py.
"""

from types import SimpleNamespace

import pytest

import routing_eval
from agent.mcp_bridge import connect_mcp
from agent.supervisor import build_workers
from tests.test_loop import FakeClient, text
from tests.test_supervisor import ROUTE_TO_RESEARCH, ROUTE_TO_RUNBOARD, call, done, fake_runboard


@pytest.fixture
def runboard():
    return fake_runboard()


@pytest.fixture
def workers(runboard):
    with connect_mcp('runboard', runboard) as connection:
        yield build_workers(connection)


# The cases


def test_there_are_two_cases_per_worker_and_one_tricky_one():
    expected = [case['expected'] for case in routing_eval.CASES]

    assert len(routing_eval.CASES) == 5
    assert expected.count('runboard') == 2
    assert [case['id'] for case in routing_eval.CASES][-1] == 'tricky'
    assert all(case['why'] for case in routing_eval.CASES)


# Reading each system's choice


def test_the_supervisors_choice_is_the_worker_it_routes_to(workers):
    client = FakeClient(call('route', ROUTE_TO_RUNBOARD))

    assert routing_eval.supervisor_choice('Record my run.', workers, client) == 'runboard'


def test_a_supervisor_that_never_gives_a_valid_decision_counts_as_invalid(workers):
    bad = {**ROUTE_TO_RESEARCH, 'worker': 'billing'}
    client = FakeClient(call('route', bad), call('route', bad))

    assert routing_eval.supervisor_choice('Who made Adam?', workers, client) == 'invalid'


def test_the_single_agents_choice_is_the_worker_of_the_first_tool_it_asks_for(workers):
    asks_runboard = FakeClient(call('mcp__runboard__create_run', {'name': 'x', 'accuracy': 1}))
    asks_research = FakeClient(call('web_search', {'query': 'Adam optimizer'}))

    assert routing_eval.single_agent_choice('Record my run.', workers, asks_runboard) == 'runboard'
    assert routing_eval.single_agent_choice('Who made Adam?', workers, asks_research) == 'research'


def test_the_single_agent_is_sent_every_tool_from_both_workers(workers):
    client = FakeClient(done('Hello.'))

    routing_eval.single_agent_choice('Hi', workers, client)

    sent = {tool['name'] for tool in client.sent[0]['tools']}
    assert sent == {'mcp__runboard__create_run', 'web_search', 'read_file', 'get_current_time'}


def test_a_single_agent_that_answers_in_text_chose_no_tool(workers):
    assert routing_eval.single_agent_choice('Hi', workers, FakeClient(done('Hello.'))) == 'no tool'


def test_the_eval_never_runs_a_tool(workers, runboard):
    # The single agent asks to save a run. The eval reads the choice and stops there.
    client = FakeClient(call('mcp__runboard__create_run', {'name': 'x', 'accuracy': 1}))

    routing_eval.single_agent_choice('Record my run.', workers, client)

    assert runboard.saved == []
    assert len(client.sent) == 1


# Counting tokens


def test_the_counting_client_adds_up_tokens_across_calls():
    class WithUsage:
        def __init__(self):
            self.messages = self

        def create(self, **kwargs):
            return SimpleNamespace(content=[text('Hi')], usage=SimpleNamespace(input_tokens=100, output_tokens=7))

    counting = routing_eval.CountingClient(WithUsage())
    counting.messages.create(messages=[])
    counting.messages.create(messages=[])

    assert counting.counts() == {'calls': 2, 'input_tokens': 200, 'output_tokens': 14}


def test_a_client_that_reports_no_usage_counts_zero_tokens():
    counting = routing_eval.CountingClient(FakeClient(done('Hi')))
    counting.messages.create(messages=[])

    assert counting.counts() == {'calls': 1, 'input_tokens': 0, 'output_tokens': 0}


# Scoring


class ScriptedClient:
    """Answers the supervisor's and the single agent's calls from two separate lists."""

    def __init__(self, routes, first_tools):
        self.routes, self.first_tools = list(routes), list(first_tools)
        self.messages = self

    def create(self, **kwargs):
        if kwargs.get('tool_choice'):  # only the supervisor forces a tool
            stop, content = call('route', {**ROUTE_TO_RESEARCH, 'worker': self.routes.pop(0)})
        else:
            stop, content = call(self.first_tools.pop(0), {})
        return SimpleNamespace(stop_reason=stop, content=content)


def test_each_system_is_scored_against_the_expected_worker(workers):
    # The supervisor gets all five right. The single agent takes the tricky one to RunBoard.
    client = ScriptedClient(
        routes=['runboard', 'runboard', 'research', 'research', 'research'],
        first_tools=['mcp__runboard__create_run'] * 2 + ['web_search', 'read_file', 'mcp__runboard__create_run'],
    )

    results = routing_eval.run_eval(workers, client, log=lambda line: None)

    assert (results['systems']['supervisor']['correct'], results['systems']['supervisor']['total']) == (5, 5)
    assert (results['systems']['single agent']['correct'], results['systems']['single agent']['total']) == (4, 5)
    assert results['cases'][-1]['choices'] == {'supervisor': ['research'], 'single agent': ['runboard']}
    assert results['systems']['supervisor']['calls'] == 5


def test_repeats_ask_every_case_more_than_once(workers):
    client = ScriptedClient(routes=['research'] * 10, first_tools=['web_search'] * 10)

    results = routing_eval.run_eval(workers, client, repeats=2, log=lambda line: None)

    assert results['systems']['supervisor']['total'] == 10
    assert results['systems']['supervisor']['correct'] == 6  # the three research cases, twice each


def test_the_table_shows_the_score_and_names_a_wrong_choice(workers):
    client = ScriptedClient(
        routes=['runboard', 'runboard', 'research', 'research', 'research'],
        first_tools=['mcp__runboard__create_run'] * 2 + ['web_search', 'read_file', 'mcp__runboard__create_run'],
    )

    printed = routing_eval.table(routing_eval.run_eval(workers, client, log=lambda line: None))

    assert '0/1 (also: runboard)' in printed
    assert 'supervisor    5/5 correct, 5 model calls' in printed
    assert 'single agent  4/5 correct, 5 model calls' in printed


# Saving


def test_an_ordinary_run_is_saved_to_its_own_dated_file():
    from datetime import datetime, timezone

    path = routing_eval.results_path(save=False, now=datetime(2026, 11, 16, 12, 30, 5, tzinfo=timezone.utc))

    assert path.name == 'routing-20261116-123005.json'
    assert path.parent.name == 'runs'
    assert path != routing_eval.RESULTS_FILE


def test_only_save_replaces_the_results_the_readme_quotes():
    assert routing_eval.results_path(save=True) == routing_eval.RESULTS_FILE
