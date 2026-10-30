"""A Claude Code PostToolUse hook: logs each Bash command to logs/claude_bash.jsonl.

Claude Code runs this script itself after each Bash call and sends the details as JSON on
stdin. It runs in Claude Code's process, not in the agent's loop: compare agent/hooks.py.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

LOG_FILE = Path(__file__).resolve().parents[1] / 'logs' / 'claude_bash.jsonl'


def main():
    event = json.load(sys.stdin)
    line = {
        'time': datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
        'tool': event.get('tool_name'),
        'command': event.get('tool_input', {}).get('command'),
    }
    LOG_FILE.parent.mkdir(exist_ok=True)
    with LOG_FILE.open('a', encoding='utf-8') as log:
        log.write(json.dumps(line, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
