"""Tests for the hooks (E3). A fake client stands in for the model."""

import json
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import hooks
from agent.hooks import guard_data_folder
from agent.loop import run_agent

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'claude_log_bash.py'


class FakeClient:
    """Asks for each tool call it was given, one per turn, then answers."""

    def __init__(self, *calls):
        self.calls = list(calls)
        self.sent = []
        self.messages = self

    def create(self, **kwargs):
        self.sent.append(list(kwargs['messages']))
        if self.calls:
            name, arguments = self.calls.pop(0)
            call = SimpleNamespace(type='tool_use', id=f'call_{len(self.sent)}', name=name, input=arguments)
            return SimpleNamespace(stop_reason='tool_use', content=[call])
        return SimpleNamespace(stop_reason='end_turn', content=[SimpleNamespace(type='text', text='Done.')])


def logged():
    return [json.loads(line) for line in hooks.LOG_FILE.read_text(encoding='utf-8').splitlines()]


def last_result(client):
    return client.sent[-1][-1]['content'][0]


def test_every_call_is_logged_with_its_time_and_duration():
    client = FakeClient(('get_current_time', {'timezone': 'UTC'}), ('get_current_time', {'timezone': 'Mars/Base'}))

    run_agent('Time?', client=client, verbose=False)

    first, second = logged()
    assert first['tool'] == 'get_current_time'
    assert first['args'] == {'timezone': 'UTC'}
    assert first['status'] == 'ok'
    assert first['duration_ms'] >= 0
    assert datetime.fromisoformat(first['time']).utcoffset() == timedelta(0)
    assert 'error' not in first
    assert second['status'] == 'error'
    assert 'Unknown timezone' in second['error']


@pytest.mark.parametrize(
    'path', ['../.env', '../../etc/passwd', '..\\.env', 'C:\\Windows\\win.ini', '/etc/passwd', 'sub/../../.env']
)
def test_the_guard_refuses_paths_outside_data(path):
    assert 'Blocked' in guard_data_folder('read_file', {'path': path})


def test_the_guard_allows_files_in_data_and_ignores_other_tools():
    assert guard_data_folder('read_file', {'path': 'notes.txt'}) is None
    assert guard_data_folder('read_file', {'path': 'sub/../notes.txt'}) is None
    assert guard_data_folder('get_current_time', {'timezone': 'UTC'}) is None


def test_a_blocked_call_is_logged_and_the_agent_recovers():
    client = FakeClient(('read_file', {'path': '../.env'}))

    answer = run_agent('Read the env file', client=client, verbose=False)

    assert answer == 'Done.'
    result = last_result(client)
    assert result['is_error'] is True
    assert 'Blocked' in result['content']
    assert logged()[0]['status'] == 'blocked'


def test_a_blocked_call_never_reaches_the_skill(monkeypatch):
    ran = []
    monkeypatch.setattr('agent.loop.run_skill', lambda *args: ran.append(args))

    run_agent('Read', client=FakeClient(('read_file', {'path': '../.env'})), verbose=False)

    assert ran == []


def test_read_file_returns_a_file_from_data():
    client = FakeClient(('read_file', {'path': 'notes.txt'}))

    run_agent('Read the notes', client=client, verbose=False)

    assert 'Attention Is All You Need' in last_result(client)['content']


def test_a_missing_file_and_a_wrong_type_are_errors():
    client = FakeClient(('read_file', {'path': 'nothing.txt'}), ('read_file', {'path': 'photo.png'}))

    run_agent('Read', client=client, verbose=False)

    assert [line['status'] for line in logged()] == ['error', 'error']


def test_a_guard_that_breaks_blocks_the_call():
    def broken(tool, arguments):
        raise ValueError('oops')

    client = FakeClient(('get_current_time', {'timezone': 'UTC'}))

    run_agent('Time?', client=client, verbose=False, pre_tool_hooks=[broken])

    assert 'Blocked' in last_result(client)['content']


def test_a_post_hook_that_breaks_does_not_stop_the_agent():
    def broken(event):
        raise OSError('disk full')

    client = FakeClient(('get_current_time', {'timezone': 'UTC'}))

    assert run_agent('Time?', client=client, verbose=False, post_tool_hooks=[broken]) == 'Done.'


def test_custom_hooks_see_each_call():
    seen = []
    client = FakeClient(('get_current_time', {'timezone': 'UTC'}))

    run_agent(
        'Time?',
        client=client,
        verbose=False,
        pre_tool_hooks=[lambda tool, arguments: seen.append(tool)],
        post_tool_hooks=[lambda event: seen.append(event.is_error)],
    )

    assert seen == ['get_current_time', False]


def test_the_claude_code_hook_script_logs_the_command(tmp_path):
    script = tmp_path / 'scripts' / 'claude_log_bash.py'
    script.parent.mkdir()
    script.write_text(SCRIPT.read_text(encoding='utf-8'), encoding='utf-8')
    event = {'tool_name': 'Bash', 'tool_input': {'command': 'git status'}}

    subprocess.run([sys.executable, str(script)], input=json.dumps(event), text=True, check=True)

    line = json.loads((tmp_path / 'logs' / 'claude_bash.jsonl').read_text(encoding='utf-8'))
    assert line['command'] == 'git status'
