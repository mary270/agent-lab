"""Ask the agent a question from the terminal.

    python main.py "What time is it in Tokyo and London?"
    python main.py --force-tool "What time is it in Tokyo?"   (shows MAX_STEPS stopping it)
"""

import argparse
import sys

from agent.loop import run_agent


def main():
    # Windows terminals default to cp1252, which crashes on characters models often use.
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

    parser = argparse.ArgumentParser(description='Ask the research agent a question.')
    parser.add_argument('question')
    parser.add_argument(
        '--force-tool',
        action='store_true',
        help='Force a tool call on every turn, so the loop only stops at MAX_STEPS.',
    )
    args = parser.parse_args()

    tool_choice = {'type': 'tool', 'name': 'get_current_time'} if args.force_tool else None
    answer = run_agent(args.question, tool_choice=tool_choice)
    print('\nAnswer:', answer)


if __name__ == '__main__':
    main()
