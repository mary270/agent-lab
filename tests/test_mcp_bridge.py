"""Tests for the MCP bridge (week 5a).

A small MCP server is built inside the test and the bridge connects to it in this process,
so the real protocol runs (initialize, list, call) with no subprocess, network or key. A
fake client stands in for the model, as in test_loop.py.
"""

import json
from types import SimpleNamespace

import pytest
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from agent import hooks
from agent.hooks import DEFAULT_POST_HOOKS, DEFAULT_PRE_HOOKS
from agent.loop import run_agent
from agent.mcp_bridge import confirm_writes, connect_mcp
from agent.registry import SKILLS, run_skill, tool_definitions
from tests.test_loop import FakeClient, text


def notes_server():
    """A tiny server: a read-only tool, a tool that writes, and one resource."""
    server = MCPServer('notes')
    saved = []

    @server.tool(annotations=ToolAnnotations(read_only_hint=True))
    def count_notes() -> int:
        """How many notes are saved."""
        return len(saved)

    @server.tool()
    def add_note(title: str) -> str:
        """Save a note. The title must not be empty."""
        if not title.strip():
            raise ToolError('The title is empty. Ask the user for a title.')
        saved.append(title)
        return f'Saved "{title}".'

    @server.resource('notes://all', description='Every saved note')
    def all_notes() -> str:
        return json.dumps(saved)

    return server


@pytest.fixture
def connection():
    with connect_mcp('notes', notes_server()) as connected:
        yield connected


def call(name, arguments, call_id='call_1'):
    """The model asking for a tool."""
    return SimpleNamespace(type='tool_use', id=call_id, name=name, input=arguments)


# Registering


def test_the_servers_tools_become_skills_with_namespaced_names(connection):
    assert connection.tools == ['mcp__notes__count_notes', 'mcp__notes__add_note', 'mcp__notes__read_resource']
    assert set(connection.tools) <= set(SKILLS)


def test_the_model_is_sent_the_servers_own_description_and_schema(connection):
    definition = next(d for d in tool_definitions() if d['name'] == 'mcp__notes__add_note')

    assert definition['description'] == 'Save a note. The title must not be empty.'
    assert definition['input_schema']['required'] == ['title']
    assert definition['input_schema']['properties']['title']['type'] == 'string'


def test_only_tools_not_marked_read_only_count_as_writing(connection):
    assert connection.writing_tools == {'mcp__notes__add_note'}


def test_the_skills_are_removed_when_the_connection_closes():
    before = set(SKILLS)
    with connect_mcp('notes', notes_server()):
        assert 'mcp__notes__add_note' in SKILLS

    assert set(SKILLS) == before


def test_a_server_without_resources_gets_no_reader():
    server = MCPServer('bare')

    @server.tool()
    def ping() -> str:
        """Answer pong."""
        return 'pong'

    with connect_mcp('bare', server) as connected:
        assert connected.tools == ['mcp__bare__ping']


# Calling


def test_a_tool_call_goes_to_the_server_and_the_text_comes_back(connection):
    assert run_skill('mcp__notes__add_note', {'title': 'Buy milk'}) == ('Saved "Buy milk".', False)
    assert run_skill('mcp__notes__count_notes', {}) == ('1', False)


def test_the_servers_own_error_message_reaches_the_model(connection):
    output, is_error = run_skill('mcp__notes__add_note', {'title': '  '})

    assert is_error is True
    assert 'Ask the user for a title' in output


def test_a_wrong_argument_is_an_error_not_a_crash(connection):
    output, is_error = run_skill('mcp__notes__add_note', {'heading': 'x'})

    assert is_error is True
    assert 'title' in output


def test_a_resource_is_read_through_the_reader_tool(connection):
    run_skill('mcp__notes__add_note', {'title': 'Buy milk'})

    assert run_skill('mcp__notes__read_resource', {'uri': 'notes://all'}) == ('["Buy milk"]', False)


def test_the_reader_tells_the_model_which_resources_exist(connection):
    definition = next(d for d in tool_definitions() if d['name'] == 'mcp__notes__read_resource')

    assert 'notes://all (Every saved note)' in definition['description']
    assert definition['input_schema']['properties']['uri']['enum'] == ['notes://all']


def test_an_unknown_resource_is_an_error_the_model_can_read(connection):
    output, is_error = run_skill('mcp__notes__read_resource', {'uri': 'notes://missing'})

    assert is_error is True
    assert 'notes://missing' in output


# In the loop, with the week 4 hooks


def test_the_agent_uses_an_mcp_tool_like_any_other_and_it_is_logged(connection):
    client = FakeClient(
        ('tool_use', [call('mcp__notes__add_note', {'title': 'Buy milk'})]),
        ('end_turn', [text('Saved it.')]),
    )

    answer = run_agent('Save a note: Buy milk', client=client, verbose=False)

    assert answer == 'Saved it.'
    result = client.sent[1]['messages'][-1]['content'][0]
    assert (result['content'], result['is_error']) == ('Saved "Buy milk".', False)
    # The E3 post hook logged the call, with no change to the hook.
    line = json.loads(hooks.LOG_FILE.read_text(encoding='utf-8').splitlines()[-1])
    assert (line['tool'], line['status']) == ('mcp__notes__add_note', 'ok')


def run_with_permission(connection, client, reply):
    """Run the agent with confirm_writes, answering its question with `reply`."""
    asked = []

    def ask(question):
        asked.append(question)
        return reply

    answer = run_agent(
        'Save a note',
        client=client,
        verbose=False,
        pre_tool_hooks=[*DEFAULT_PRE_HOOKS, confirm_writes(connection, ask=ask)],
        post_tool_hooks=DEFAULT_POST_HOOKS,
    )
    return answer, asked


def test_a_writing_tool_runs_when_the_user_says_yes(connection):
    client = FakeClient(
        ('tool_use', [call('mcp__notes__add_note', {'title': 'Buy milk'})]),
        ('end_turn', [text('Done.')]),
    )

    _, asked = run_with_permission(connection, client, reply='y')

    assert len(asked) == 1 and 'mcp__notes__add_note' in asked[0]
    assert run_skill('mcp__notes__count_notes', {}) == ('1', False)


def test_a_writing_tool_is_blocked_when_the_user_says_no(connection):
    client = FakeClient(
        ('tool_use', [call('mcp__notes__add_note', {'title': 'Buy milk'})]),
        ('end_turn', [text('I did not save it.')]),
    )

    run_with_permission(connection, client, reply='')  # just Enter means no

    result = client.sent[1]['messages'][-1]['content'][0]
    assert result['is_error'] is True and 'did not allow' in result['content']
    assert run_skill('mcp__notes__count_notes', {}) == ('0', False)  # nothing was saved
    line = json.loads(hooks.LOG_FILE.read_text(encoding='utf-8').splitlines()[-1])
    assert line['status'] == 'blocked'


def test_a_read_only_tool_does_not_ask(connection):
    client = FakeClient(
        ('tool_use', [call('mcp__notes__count_notes', {})]),
        ('tool_use', [call('mcp__notes__read_resource', {'uri': 'notes://all'}, call_id='call_2')]),
        ('end_turn', [text('None yet.')]),
    )

    _, asked = run_with_permission(connection, client, reply='n')

    assert asked == []
