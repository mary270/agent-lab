"""Week 5a: an MCP client for the agent. It turns an MCP server's tools into skills.

In week 4 every tool was a Python function in this repo. An MCP server is a separate
program that offers tools over a protocol, so any client can use them: Claude Code, the
Inspector, or this agent. This file is the client side:

    with connect_mcp('runboard', server) as connection:
        run_agent('What are my top runs?')

Inside the "with", each of the server's tools is a skill in the registry, so the loop, the
hooks and the log treat it exactly like a week 4 tool. Nothing in loop.py changes.

Three things an MCP host does, which this client therefore has to do itself:

1. Names. A tool is registered as mcp__<server>__<tool> (the convention Claude Code uses),
   so two servers can both have a tool called "search" without clashing.
2. Resources. A resource is data the app chooses to read, and the model cannot ask for one
   on its own. This client gives the model one extra tool, read_resource, to fetch them.
3. Permission. Claude Code asks the user before a tool runs. Here confirm_writes() is a pre
   hook that asks before any tool the server has not marked read-only.

The MCP SDK is async and the loop is not. anyio's "blocking portal" runs the async client on
a background thread and lets normal code call it, so one connection stays open for the
whole conversation instead of starting the server again for every call.
"""

from contextlib import contextmanager
from dataclasses import dataclass, field

from anyio.from_thread import start_blocking_portal
from mcp import Client

from .registry import SKILLS, Skill


@dataclass
class McpConnection:
    """What connect_mcp() hands back: the skills it registered, by their full names."""

    server: str
    tools: list = field(default_factory=list)
    # Tools the server did not mark read-only. These change something, so they need a yes.
    writing_tools: set = field(default_factory=set)


def skill_name(server, tool):
    return f'mcp__{server}__{tool}'


def result_text(content):
    """The text of a tool result or a resource. Other kinds of content are only named."""
    return '\n'.join(getattr(block, 'text', None) or f'[{type(block).__name__}]' for block in content)


def make_tool(portal, client, tool):
    """A skill function that calls one MCP tool and returns (text, is_error) like any skill."""

    def call(**arguments):
        try:
            result = portal.call(client.call_tool, tool.name, arguments)
        except Exception as error:  # the server died, or refused the request itself
            return f'The MCP call failed ({type(error).__name__}): {error}', True
        # The server's own "this went wrong" arrives as a normal result marked is_error.
        return result_text(result.content), bool(result.is_error)

    return call


def make_resource_reader(portal, client):
    def read_resource(uri):
        try:
            result = portal.call(client.read_resource, uri)
        except Exception as error:
            return f'Could not read {uri}: {error}', True
        return result_text(result.contents), False

    return read_resource


def register(server, portal, client):
    """Add the server's tools, and a reader for its resources, to the skill registry."""
    connection = McpConnection(server)

    def add(name, description, input_schema, function):
        if name in SKILLS:
            raise ValueError(f'A skill called "{name}" is already registered.')
        SKILLS[name] = Skill(name, description, input_schema, function)
        connection.tools.append(name)

    for tool in portal.call(client.list_tools).tools:
        name = skill_name(server, tool.name)
        # The server's description and JSON schema go to the model unchanged.
        add(name, tool.description or '', tool.input_schema, make_tool(portal, client, tool))
        if not (tool.annotations and tool.annotations.read_only_hint):
            connection.writing_tools.add(name)

    resources = portal.call(client.list_resources).resources
    if resources:
        listed = '; '.join(f'{resource.uri} ({resource.description})' for resource in resources)
        add(
            skill_name(server, 'read_resource'),
            f'Read one resource (read-only data) from the {server} server. Available: {listed}',
            {
                'type': 'object',
                'properties': {'uri': {'type': 'string', 'enum': [str(r.uri) for r in resources]}},
                'required': ['uri'],
            },
            make_resource_reader(portal, client),
        )
    return connection


@contextmanager
def connect_mcp(server, target):
    """Connect to an MCP server and register its tools as skills until the block ends.

    target is how to reach the server: StdioServerParameters to start it as a subprocess, a
    URL for one over HTTP, or (in the tests) an MCPServer object in this process.
    """
    with start_blocking_portal() as portal:
        # Entering the client runs the MCP handshake (initialize); leaving it closes the
        # connection and stops the subprocess.
        with portal.wrap_async_context_manager(Client(target)) as client:
            connection = register(server, portal, client)
            try:
                yield connection
            finally:
                for name in connection.tools:
                    SKILLS.pop(name, None)


def confirm_writes(connection, ask=input):
    """A pre hook that asks the user before a tool that changes something.

    An MCP host such as Claude Code asks for permission before it runs a tool. This agent
    is its own host, so without this hook the model alone would decide to write.
    """

    def confirm_writes(tool, arguments):
        if tool not in connection.writing_tools:
            return None
        answer = ask(f'\nAllow {tool} with {arguments}? [y/N] ')
        if answer.strip().lower() in ('y', 'yes'):
            return None
        return 'Blocked: the user did not allow this call. Do not try again. Tell the user it was not done.'

    return confirm_writes
