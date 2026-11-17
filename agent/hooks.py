"""E3: hooks. Code that runs around every tool call, without touching the skills.

    pre hooks  ->  the skill  ->  post hooks

A pre hook gets (tool, arguments) and can veto the call by returning a refusal message. The
skill then never runs, and the model gets the refusal as an error tool_result, so it can
recover. A post hook gets a ToolEvent with the result and how long the call took.

Logging and safety live here instead of in each skill, so a new skill gets both for free and
cannot forget them.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from . import tracing

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data'
LOG_FILE = ROOT / 'logs' / 'tool_calls.jsonl'
MAX_LOGGED_ERROR = 300
MEMORY_TOOLS = {
    'remember': 'key-value',
    'recall': 'key-value',
    'save_note': 'vector',
    'search_notes': 'vector',
    'index_file': 'vector',
}


@dataclass(frozen=True)
class ToolEvent:
    tool: str
    arguments: dict
    started_at: str  # ISO-8601, UTC
    duration_ms: float
    output: str
    is_error: bool
    blocked: bool


def data_path(path):
    """Where a path given to a file tool really points. Paths are relative to ./data."""
    return (DATA_DIR / path).resolve()


def guard_data_folder(tool, arguments):
    """Refuse any "path" argument outside ./data, including ../ tricks and absolute paths."""
    path = arguments.get('path')
    if path is None:
        return None
    if not data_path(str(path)).is_relative_to(DATA_DIR.resolve()):
        return f'Blocked: "{path}" is outside the data folder. Only files in ./data can be read.'
    return None


def call_budget(limits):
    """A pre hook that gives each listed tool a budget of calls, for one task: {'web_search': 4}.

    The call after the budget is refused with a message that tells the model what to do next:
    answer from what it already has. A counter lives inside the hook, so build a new one for
    every task, or the second task would start with the first one's calls already used.
    """
    used = {}

    def limit_tool_calls(tool, arguments):
        limit = limits.get(tool)
        if limit is None:
            return None
        used[tool] = used.get(tool, 0) + 1
        if used[tool] > limit:
            return (
                f'Blocked: you have used all {limit} {tool} calls allowed for this task. Write your '
                'answer now from what the earlier results showed, and say what you could not confirm.'
            )
        return None

    return limit_tool_calls


def log_tool_call(event):
    """Append one JSON line per call to logs/tool_calls.jsonl."""
    status = 'blocked' if event.blocked else 'error' if event.is_error else 'ok'
    line = {
        'time': event.started_at,
        'tool': event.tool,
        'args': event.arguments,
        'duration_ms': round(event.duration_ms, 1),
        'status': status,
    }
    if event.tool in MEMORY_TOOLS:
        line['memory'] = MEMORY_TOOLS[event.tool]
    if status != 'ok':
        line['error'] = event.output[:MAX_LOGGED_ERROR]
    # Week 5a: inside a traced request, the line says which request and which agent it was.
    if tracing.current_trace_id():
        line['trace_id'] = tracing.current_trace_id()
        line['agent'] = tracing.current_agent()
    LOG_FILE.parent.mkdir(exist_ok=True)
    with LOG_FILE.open('a', encoding='utf-8') as log:
        log.write(json.dumps(line, ensure_ascii=False) + '\n')


DEFAULT_PRE_HOOKS = [guard_data_folder]
DEFAULT_POST_HOOKS = [log_tool_call]


def run_pre_hooks(hooks, tool, arguments):
    """The first refusal, or None if every hook allows the call."""
    for hook in hooks:
        try:
            refusal = hook(tool, arguments)
        except Exception as error:  # a guard that breaks must block, not let the call through
            return f'Blocked: the {hook.__name__} check failed ({type(error).__name__}).'
        if refusal:
            return refusal
    return None


def run_post_hooks(hooks, event):
    """Run every hook. A broken one (a full disk, say) must not end the agent's work."""
    for hook in hooks:
        try:
            hook(event)
        except Exception as error:
            print(f'Warning: the {hook.__name__} hook failed ({type(error).__name__}).')
