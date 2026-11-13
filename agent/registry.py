"""E2: the skill registry. One place that knows every tool the agent has.

A skill is a plain Python function with the @skill decorator on top:

    @skill(description='...', input_schema={...})
    def my_tool(arg): ...
        return text, is_error

The decorator stores the function with its name, description and JSON schema. The loop then
asks the registry for the tool definitions to send to Claude, and for the function to run.
Adding a tool is one decorated function: nothing else in the program changes.
"""

from dataclasses import dataclass
from typing import Callable

SKILLS = {}


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    input_schema: dict
    function: Callable

    def definition(self):
        """The tool definition the Anthropic API expects."""
        return {'name': self.name, 'description': self.description, 'input_schema': self.input_schema}


def skill(description, input_schema, name=None):
    """Register the decorated function as a tool. The name defaults to the function's name."""

    def register(function):
        skill_name = name or function.__name__
        if skill_name in SKILLS:
            raise ValueError(f'A skill called "{skill_name}" is already registered.')
        SKILLS[skill_name] = Skill(skill_name, description, input_schema, function)
        return function

    return register


def tool_definitions(names=None):
    """The tools=[...] list for messages.create, built from the registry.

    names limits the list to those skills, so an agent can be given only the tools for its
    job (week 5a: each worker has its own). None means every skill. A name that is not
    registered is a mistake in the caller, so it raises instead of being skipped.
    """
    if names is None:
        return [s.definition() for s in SKILLS.values()]
    unknown = [name for name in names if name not in SKILLS]
    if unknown:
        raise ValueError(f'No skill called {", ".join(unknown)} is registered.')
    return [SKILLS[name].definition() for name in names]


def run_skill(name, arguments):
    """Run one skill. Always returns (text, is_error), so a bad call never crashes the loop."""
    found = SKILLS.get(name)
    if found is None:
        return f'There is no tool called "{name}".', True
    try:
        return found.function(**arguments)
    except TypeError as error:  # missing or unexpected arguments
        return f'Bad arguments for {name}: {error}', True
