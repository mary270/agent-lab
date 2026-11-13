"""Week 5a: my own agent as a second client of the RunBoard MCP server.

    python mcp_demo.py
    python mcp_demo.py "Record a run in Digits baseline: MLP 64, adam, learning rate 0.005, \
batch size 32, 20 epochs, accuracy 97.5, named mlp-64-from-my-agent."

The server is the runboard-mcp project (github.com/mary270/runboard-mcp). This script starts
it as a subprocess, the same way Claude Code does, and gives its tools to the week 4 loop.
Before it runs: start RunBoard, and put a RunBoard API key in runboard-mcp/.env.

The first client was Claude Code. Both use the same server without any change to it, which
is the point of MCP.
"""

import os
import sys
from pathlib import Path

from mcp import StdioServerParameters

from agent.hooks import DEFAULT_PRE_HOOKS
from agent.loop import run_agent
from agent.mcp_bridge import confirm_writes, connect_mcp

# The server's folder: next to this repo unless RUNBOARD_MCP_DIR says otherwise.
SERVER_DIR = Path(os.environ.get('RUNBOARD_MCP_DIR') or Path(__file__).resolve().parent.parent / 'runboard-mcp')
QUESTION = 'What are my top runs in RunBoard? List each with its project, model and accuracy.'


def runboard_server():
    """How to start the server: uv runs it inside its own project and environment."""
    return StdioServerParameters(command='uv', args=['run', '--directory', str(SERVER_DIR), 'runboard-mcp'])


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    question = ' '.join(sys.argv[1:]) or QUESTION
    if not SERVER_DIR.is_dir():
        sys.exit(f'The runboard-mcp folder was not found at {SERVER_DIR}. Set RUNBOARD_MCP_DIR.')

    with connect_mcp('runboard', runboard_server()) as connection:
        print('Connected. Tools from the server:', ', '.join(connection.tools))
        print(f'\n=== {question}\n')
        # The week 4 guard stays, and one more pre hook asks before a tool that writes.
        answer = run_agent(question, pre_tool_hooks=[*DEFAULT_PRE_HOOKS, confirm_writes(connection)])
    print('\nAnswer:', answer)
    print('\nEvery tool call is in logs/tool_calls.jsonl.')


if __name__ == '__main__':
    main()
