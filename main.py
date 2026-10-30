"""Ask the agent a question from the terminal.

    python main.py "What time is it in Tokyo and London?"
    python main.py --force-tool "What time is it in Tokyo?"   (shows MAX_STEPS stopping it)
    python main.py --chat                                     (many questions, one conversation)
    python main.py --chat --context-only --max-history 4      (no tools, and it forgets)
"""

import argparse
import sys

from agent.loop import run_agent


def chat(max_history, use_tools):
    """In-context memory: every question is added to the same history list."""
    history = []
    print('Type a question. An empty line ends the chat.')
    while True:
        try:
            question = input('\nYou: ').strip()
        except EOFError:
            return
        if not question:
            return
        before = len(history)
        try:
            answer = run_agent(question, history=history, max_history=max_history, use_tools=use_tools)
        except RuntimeError as error:  # one failed question should not end the chat
            del history[before:]
            print(f'\nThat question failed, try again: {error}')
            continue
        print('\nAnswer:', answer)
        print(f'({len(history)} messages in the history)')


def main():
    # Windows terminals default to cp1252, which crashes on characters models often use.
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

    parser = argparse.ArgumentParser(description='Ask the research agent a question.')
    parser.add_argument('question', nargs='?')
    parser.add_argument(
        '--force-tool',
        action='store_true',
        help='Force a tool call on every turn, so the loop only stops at MAX_STEPS.',
    )
    parser.add_argument('--chat', action='store_true', help='Keep asking in one conversation.')
    parser.add_argument('--max-history', type=int, help='Keep only the last N messages.')
    parser.add_argument('--context-only', action='store_true', help='Give the model no tools.')
    args = parser.parse_args()

    if args.chat:
        chat(args.max_history, use_tools=not args.context_only)
        return
    if not args.question:
        parser.error('give a question, or use --chat')

    tool_choice = {'type': 'tool', 'name': 'get_current_time'} if args.force_tool else None
    answer = run_agent(args.question, tool_choice=tool_choice)
    print('\nAnswer:', answer)


if __name__ == '__main__':
    main()
