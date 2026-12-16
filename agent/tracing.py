"""Week 5a: tracing. One tree per request, showing every agent, model call and tool call.

The week 4 log (logs/tool_calls.jsonl) is a flat list of tool calls. With a supervisor and
workers that is not enough: it cannot say which agent made a call, which request it belonged
to, or what the model calls cost. A trace can:

    trace      everything that happened for one user request. It has one trace_id.
    span       one piece of that work, with a start, a duration and a status. It has a
               span_id, and a parent_id that points at the span it happened inside.

    request
      invoke_agent supervisor
        chat                          <- the routing call, with its tokens
        invoke_agent runboard
          chat                        <- the worker's first step
          execute_tool create_run     <- with arguments, duration, result size
          chat
          chat                        <- the report

There are three kinds of span: "agent", "llm" (one model call) and "tool". Each finished
span is one JSON line in logs/traces.jsonl, so a run can be read and replayed later with no
service running. The attribute names follow OpenTelemetry's GenAI conventions (gen_ai.*),
so the same spans could later be sent to Langfuse or another tracing tool.

Nothing here runs unless a trace was started: span() does nothing outside start_trace(), so
the week 4 demos behave as before.
"""

import functools
import json
import re
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

TRACE_FILE = Path(__file__).resolve().parents[1] / 'logs' / 'traces.jsonl'
MAX_VALUE_CHARS = 200  # longer argument values are cut, so one span cannot hold a whole file
REDACTED = '[redacted]'
# Argument names that hold a secret, and values that look like an API key whatever the name.
SECRET_NAME = re.compile(r'key|token|secret|password|authorization|credential', re.IGNORECASE)
SECRET_VALUE = re.compile(r'\b(rb_|sk-|gsk_|ghp_|xox[bp]-)[A-Za-z0-9_\-]{8,}')


@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_id: str | None
    name: str
    kind: str  # agent, llm or tool
    start_time: str  # ISO-8601, UTC
    duration_ms: float = 0.0
    status: str = 'ok'  # ok or error
    attributes: dict = field(default_factory=dict)


@dataclass
class Trace:
    trace_id: str
    spans: list = field(default_factory=list)  # in the order they finished


# The trace and span the current code is running inside. A ContextVar (not a global) keeps
# them correct if two requests are ever handled at the same time.
_trace = ContextVar('trace', default=None)
_span = ContextVar('span', default=None)


def current_trace_id():
    trace = _trace.get()
    return trace.trace_id if trace else None


def current_agent():
    """The name of the agent the current code is running for, or None outside any agent."""
    span = _span.get()
    return span.attributes.get('gen_ai.agent.name') if span else None


def redact(value, name='', cut=True):
    """A copy of a tool argument that is safe to store: no secrets, no very long text.

    cut=False keeps long text whole. A saved transcript needs that: a tool result cut to 200
    characters could not be replayed faithfully. Secrets are removed either way.
    """
    if isinstance(value, dict):
        return {key: redact(item, str(key), cut) for key, item in value.items()}
    if isinstance(value, list):
        return [redact(item, name, cut) for item in value]
    if SECRET_NAME.search(name) and value not in (None, ''):
        return REDACTED
    if isinstance(value, str):
        value = SECRET_VALUE.sub(REDACTED, value)
        if cut and len(value) > MAX_VALUE_CHARS:
            return value[:MAX_VALUE_CHARS] + f'... ({len(value)} characters)'
    return value


def write_span(span):
    TRACE_FILE.parent.mkdir(exist_ok=True)
    with TRACE_FILE.open('a', encoding='utf-8') as file:
        file.write(json.dumps(asdict(span), ensure_ascii=False) + '\n')


@contextmanager
def span(name, kind, **attributes):
    """Record the block as one span, a child of the span it runs inside.

    Yields the Span so the block can add attributes (token counts, result size) once it
    knows them, or None when no trace is active. An exception marks the span as an error
    and is raised again: tracing must never hide a failure.
    """
    trace = _trace.get()
    if trace is None:
        yield None
        return
    parent = _span.get()
    # An agent's name is passed down, so every model and tool call knows whose it is.
    if parent and 'gen_ai.agent.name' not in attributes and 'gen_ai.agent.name' in parent.attributes:
        attributes['gen_ai.agent.name'] = parent.attributes['gen_ai.agent.name']
    current = Span(
        trace_id=trace.trace_id,
        span_id=uuid.uuid4().hex[:16],
        parent_id=parent.span_id if parent else None,
        name=name,
        kind=kind,
        start_time=datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
        attributes=attributes,
    )
    token = _span.set(current)
    timer = time.perf_counter()
    try:
        yield current
    except Exception as error:
        current.status = 'error'
        current.attributes['error.type'] = type(error).__name__
        raise
    finally:
        current.duration_ms = round((time.perf_counter() - timer) * 1000, 1)
        _span.reset(token)
        trace.spans.append(current)
        try:
            write_span(current)
        except OSError:  # a full disk must not end the agent's work
            pass


@contextmanager
def start_trace(request):
    """Trace everything inside the block as one request. Yields the Trace, with its spans.

    If a trace is already active, the block joins it instead of starting a second one.
    """
    if _trace.get() is not None:
        yield _trace.get()
        return
    trace = Trace(trace_id=uuid.uuid4().hex)
    token = _trace.set(trace)
    try:
        with span('request', 'agent', **{'request.text': redact(request)}):
            yield trace
    finally:
        _trace.reset(token)


def agent_span(name):
    """The span for one agent's whole turn (OpenTelemetry's "invoke_agent")."""
    return span(f'invoke_agent {name}', 'agent', **{'gen_ai.operation.name': 'invoke_agent', 'gen_ai.agent.name': name})


class TracedClient:
    """Wraps a model client so that every call is an "llm" span with its token counts."""

    def __init__(self, client):
        self.client = client
        self.messages = self

    def create(self, **kwargs):
        with span('chat', 'llm', **{'gen_ai.operation.name': 'chat'}) as current:
            response = self.client.messages.create(**kwargs)
            if current is not None:
                usage = getattr(response, 'usage', None)
                current.attributes.update(
                    {
                        'gen_ai.request.model': getattr(self.client, 'model', None) or kwargs.get('model'),
                        'gen_ai.usage.input_tokens': getattr(usage, 'input_tokens', 0) or 0,
                        'gen_ai.usage.output_tokens': getattr(usage, 'output_tokens', 0) or 0,
                        'gen_ai.response.finish_reasons': [getattr(response, 'stop_reason', None)],
                        'llm.tools_sent': len(kwargs.get('tools') or []),
                    }
                )
            return response


def traced(client):
    """The client wrapped for tracing, once: wrapping a traced client again changes nothing."""
    return client if isinstance(client, TracedClient) else TracedClient(client)


def trace_tool_call(run_tool):
    """Decorator for the one place tools are run (loop.run_tool): each call becomes a "tool" span.

    Because every tool of every agent goes through that one function, decorating it is
    enough to trace them all, including tools that come from an MCP server.
    """

    @functools.wraps(run_tool)
    def traced_run_tool(block, *args, **kwargs):
        attributes = {
            'gen_ai.operation.name': 'execute_tool',
            'gen_ai.tool.name': block.name,
            'gen_ai.tool.call.id': block.id,
            'gen_ai.tool.call.arguments': redact(block.input),
        }
        with span(f'execute_tool {block.name}', 'tool', **attributes) as current:
            result = run_tool(block, *args, **kwargs)
            if current is not None:
                # A tool that fails returns an error result, it does not raise. So the
                # status is read from the result, or the span would always say "ok".
                current.attributes['tool.result.size'] = len(result['content'])
                current.attributes['tool.blocked'] = result['content'].startswith('Blocked:')
                if result['is_error']:
                    current.status = 'error'
                    current.attributes['error.message'] = redact(result['content'])
            return result

    return traced_run_tool


# Reading traces back


def read_spans(trace_id=None, path=None):
    """The spans of one trace from the file, or of the most recent trace when no id is given."""
    path = path or TRACE_FILE
    if not path.exists():
        return []
    spans = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not spans:
        return []
    trace_id = trace_id or spans[-1]['trace_id']
    return [item for item in spans if item['trace_id'] == trace_id]


def _as_dict(item):
    return item if isinstance(item, dict) else asdict(item)


def tree(spans):
    """The trace as indented text: each span under its parent, in the order they started."""
    spans = sorted((_as_dict(item) for item in spans), key=lambda item: item['start_time'])
    children = {}
    for item in spans:
        children.setdefault(item['parent_id'], []).append(item)

    def line(item):
        attributes = item['attributes']
        parts = [f"{item['duration_ms']:.0f} ms"]
        if item['kind'] == 'llm':
            parts.append(
                f"{attributes.get('gen_ai.usage.input_tokens', 0)} in + "
                f"{attributes.get('gen_ai.usage.output_tokens', 0)} out tokens"
            )
        if item['kind'] == 'tool':
            parts.append(f"result {attributes.get('tool.result.size', 0)} chars")
            if attributes.get('tool.blocked'):
                parts.append('BLOCKED')
        if item['status'] == 'error':
            parts.append('ERROR')
        return f"{item['name']}  ({', '.join(parts)})"

    lines = []

    def walk(parent_id, depth):
        for item in children.get(parent_id, []):
            lines.append('  ' * depth + line(item))
            walk(item['span_id'], depth + 1)

    walk(None, 0)
    return '\n'.join(lines)


def tokens_by_agent(spans):
    """Model calls and tokens per agent: {'supervisor': {'calls': 1, 'input_tokens': ..., ...}}."""
    totals = {}
    for item in (_as_dict(item) for item in spans):
        if item['kind'] != 'llm':
            continue
        agent = item['attributes'].get('gen_ai.agent.name') or 'no agent'
        row = totals.setdefault(agent, {'calls': 0, 'input_tokens': 0, 'output_tokens': 0})
        row['calls'] += 1
        row['input_tokens'] += item['attributes'].get('gen_ai.usage.input_tokens', 0)
        row['output_tokens'] += item['attributes'].get('gen_ai.usage.output_tokens', 0)
    return totals
