"""Tests for the skill registry (E2)."""

import pytest

import agent.skills  # noqa: F401  (registers the real skills)
from agent.registry import SKILLS, run_skill, skill, tool_definitions


@pytest.fixture
def clean_registry():
    """Remove any skill a test adds, so tests do not affect each other."""
    before = dict(SKILLS)
    yield
    SKILLS.clear()
    SKILLS.update(before)


def test_the_tool_list_is_built_from_the_registry():
    names = {tool['name'] for tool in tool_definitions()}

    assert names == {
        'get_current_time',
        'read_file',
        'index_file',
        'remember',
        'recall',
        'save_note',
        'search_notes',
        'web_search',
    }
    for tool in tool_definitions():
        assert set(tool) == {'name', 'description', 'input_schema'}


def test_a_new_skill_is_one_decorated_function(clean_registry):
    @skill(
        description='Add two numbers.',
        input_schema={
            'type': 'object',
            'properties': {'a': {'type': 'number'}, 'b': {'type': 'number'}},
            'required': ['a', 'b'],
        },
    )
    def add(a, b):
        return str(a + b), False

    assert 'add' in [tool['name'] for tool in tool_definitions()]
    assert run_skill('add', {'a': 2, 'b': 3}) == ('5', False)


def test_two_skills_cannot_share_a_name(clean_registry):
    with pytest.raises(ValueError):

        @skill(description='Another search.', input_schema={'type': 'object'})
        def web_search():
            return '', False


def test_unknown_tools_and_bad_arguments_are_errors_not_crashes():
    output, is_error = run_skill('launch_rocket', {})
    assert is_error is True
    assert 'no tool called' in output

    output, is_error = run_skill('get_current_time', {'city': 'Tokyo'})
    assert is_error is True
    assert 'Bad arguments' in output


def test_the_tool_list_can_be_limited_to_some_skills_in_the_order_given():
    names = [tool['name'] for tool in tool_definitions(['web_search', 'get_current_time'])]

    assert names == ['web_search', 'get_current_time']


def test_an_empty_list_means_no_tools_not_every_tool():
    assert tool_definitions([]) == []


def test_asking_for_a_skill_that_is_not_registered_is_an_error():
    with pytest.raises(ValueError, match='launch_rocket'):
        tool_definitions(['get_current_time', 'launch_rocket'])
