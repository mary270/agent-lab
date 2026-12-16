"""Week 5a: saved transcripts, so a run can be replayed after it has ended.

A trace (agent/tracing.py) says what happened and how long it took. A transcript holds what
was said: the exact messages one agent sent to the model, with its instructions and its tool
definitions. That is everything needed to ask the model the same thing again.

During a traced request, each agent's conversation is saved to

    logs/transcripts/<trace id>-<agent>.json

after every step, so a run that crashes still leaves its transcript up to that point. The
tool definitions are saved in full (not only their names), so a replay needs neither the
skill registry nor a running MCP server.
"""

import json
from pathlib import Path
from types import SimpleNamespace

from . import tracing

TRANSCRIPT_DIR = Path(__file__).resolve().parents[1] / 'logs' / 'transcripts'
ID_CHARS = 12  # enough of the trace id to be unique in a folder, and short enough to type


def plain_block(block):
    """One content block as a dict. Model replies are objects; tool results already are dicts."""
    if isinstance(block, dict):
        return block
    if block.type == 'tool_use':
        return {'type': 'tool_use', 'id': block.id, 'name': block.name, 'input': block.input}
    return {'type': 'text', 'text': getattr(block, 'text', '')}


def plain(messages):
    """The conversation as plain JSON data."""
    return [
        {
            'role': message['role'],
            'content': message['content']
            if isinstance(message['content'], str)
            else [plain_block(block) for block in message['content']],
        }
        for message in messages
    ]


def as_messages(saved):
    """Saved messages in the shape the loop and the model clients expect.

    The model's own blocks (text and tool_use) become objects again. Tool results stay dicts.
    """

    def block(item):
        return item if item['type'] == 'tool_result' else SimpleNamespace(**item)

    return [
        {
            'role': message['role'],
            'content': message['content']
            if isinstance(message['content'], str)
            else [block(item) for item in message['content']],
        }
        for message in saved
    ]


def path_for(trace_id, agent):
    return TRANSCRIPT_DIR / f'{trace_id[:ID_CHARS]}-{agent}.json'


def save_if_tracing(system, tools, messages):
    """Save the current agent's conversation. Does nothing outside a traced request."""
    trace_id, agent = tracing.current_trace_id(), tracing.current_agent()
    if not trace_id or not agent:
        return None
    path = path_for(trace_id, agent)
    transcript = {
        'trace_id': trace_id,
        'agent': agent,
        'system': system,
        'tools': tools,
        'messages': tracing.redact(plain(messages), cut=False),
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(transcript, indent=2, ensure_ascii=False), encoding='utf-8')
    except OSError:  # a full disk must not end the agent's work
        return None
    return path


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def find(name):
    """A transcript by its file name or the start of it (for example "6a8cc06b" or "6a8cc06b35d0-runboard")."""
    exact = TRANSCRIPT_DIR / name
    if exact.is_file():
        return exact
    matches = sorted(TRANSCRIPT_DIR.glob(f'{name}*.json')) if TRANSCRIPT_DIR.is_dir() else []
    return matches[0] if len(matches) == 1 else None


def all_transcripts():
    """Every saved transcript, oldest first."""
    if not TRANSCRIPT_DIR.is_dir():
        return []
    return sorted(TRANSCRIPT_DIR.glob('*.json'), key=lambda path: path.stat().st_mtime)
