"""Week 5a: replay a saved run up to one step, with a tool result of my choosing.

When an agent gives a bad answer, the first question is: was it the model or the tool? A
trace shows where things went wrong, but not who is to blame. A replay answers that. It
takes the saved conversation up to step N, puts a tool result I choose in place of the real
one, and asks the model for its next move:

    the model does the right thing with a good result   -> the tool was at fault
    the model still goes wrong with a good result       -> the model (or its prompt) is

    python replay.py --list                              (every saved transcript)
    python replay.py 6a8cc06b35d0-runboard               (show its steps)
    python replay.py 6a8cc06b35d0-runboard --step 1      (ask again with the recorded result)
    python replay.py 6a8cc06b35d0-runboard --step 1 --result "Friday 13:00 (JST)"
    python replay.py 6a8cc06b35d0-runboard --step 1 --result "Service down" --error

A step is one turn in which the model asked for a tool. A replay makes one model call and
runs no tool, so it can never write anything. Transcripts are saved by traced requests
(supervisor_demo.py) in logs/transcripts/.
"""

import argparse
import sys

from agent import loop, transcripts
from agent.tracing import MAX_VALUE_CHARS


def tool_steps(messages):
    """The positions of the model's turns that asked for a tool. Step 1 is the first of them."""
    return [
        index
        for index, message in enumerate(messages)
        if message['role'] == 'assistant'
        and not isinstance(message['content'], str)
        and any(block['type'] == 'tool_use' for block in message['content'])
    ]


def short(value):
    text = str(value).replace('\n', ' ')
    return text if len(text) <= MAX_VALUE_CHARS else text[:MAX_VALUE_CHARS] + '...'


def describe_steps(transcript):
    """Each step as text: what the model asked for and what the tool answered."""
    messages = transcript['messages']
    lines = []
    for number, index in enumerate(tool_steps(messages), start=1):
        calls = [block for block in messages[index]['content'] if block['type'] == 'tool_use']
        results = messages[index + 1]['content'] if index + 1 < len(messages) else []
        for position, call in enumerate(calls):
            result = results[position] if position < len(results) else None
            lines.append(f"step {number}: {call['name']}({call['input']})")
            if result:
                lines.append(f"        {'ERROR ' if result.get('is_error') else ''}<- {short(result['content'])}")
    return '\n'.join(lines) or 'This transcript has no tool calls.'


def messages_for_replay(transcript, step, result=None, is_error=False):
    """The conversation up to step N, ending with that step's tool results.

    result replaces the content of the step's first tool result. Without it, the recorded
    result is sent again, which shows whether the model simply answers differently each time.
    """
    messages = transcript['messages']
    steps = tool_steps(messages)
    if not 1 <= step <= len(steps):
        raise ValueError(f'This transcript has {len(steps)} step(s). Choose a step from 1 to {len(steps)}.')
    index = steps[step - 1]
    calls = [block for block in messages[index]['content'] if block['type'] == 'tool_use']
    recorded = messages[index + 1]['content'] if index + 1 < len(messages) else []
    results = [
        dict(recorded[position])
        if position < len(recorded)
        else {'type': 'tool_result', 'tool_use_id': call['id'], 'content': '', 'is_error': False}
        for position, call in enumerate(calls)
    ]
    if result is not None:
        results[0] = {**results[0], 'content': result, 'is_error': is_error}
    return [*messages[: index + 1], {'role': 'user', 'content': results}]


def replay(transcript, step, client, result=None, is_error=False):
    """Ask the model for its next move after step N. Returns ('text', answer) or ('tool', name, input)."""
    messages = transcripts.as_messages(messages_for_replay(transcript, step, result, is_error))
    response = client.messages.create(
        model=loop.MODEL,
        max_tokens=loop.MAX_TOKENS,
        system=transcript['system'],
        tools=transcript['tools'],
        messages=messages,
    )
    call = next((block for block in response.content if block.type == 'tool_use'), None)
    if call is not None:
        return ('tool', call.name, call.input)
    return ('text', ''.join(block.text for block in response.content if block.type == 'text'))


def describe_move(move):
    if move[0] == 'tool':
        return f'The model asks for another tool: {move[1]}({move[2]})'
    return f'The model answers: {move[1]}'


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description='Replay a saved transcript up to one step.')
    parser.add_argument('transcript', nargs='?', help='A transcript name, or the start of one.')
    parser.add_argument('--list', action='store_true', help='List every saved transcript.')
    parser.add_argument('--step', type=int, help='The step to replay up to.')
    parser.add_argument('--result', help='A tool result to use in place of the recorded one.')
    parser.add_argument('--error', action='store_true', help='Mark the --result as a tool error.')
    args = parser.parse_args()

    if args.list or not args.transcript:
        for path in transcripts.all_transcripts():
            print(path.stem)
        return
    path = transcripts.find(args.transcript)
    if path is None:
        sys.exit(f'No single transcript starts with "{args.transcript}". Try: python replay.py --list')
    transcript = transcripts.load(path)
    print(f"{path.stem}: agent {transcript['agent']}, trace {transcript['trace_id']}\n")
    print(describe_steps(transcript))
    if args.step is None:
        return

    try:
        messages_for_replay(transcript, args.step)
    except ValueError as error:
        sys.exit(str(error))
    using = f'this result: {short(args.result)}' if args.result is not None else 'the recorded result'
    print(f"\nReplaying up to step {args.step} with {using}{' (as an error)' if args.error else ''}\n")
    print(describe_move(replay(transcript, args.step, loop.default_client(), args.result, args.error)))


if __name__ == '__main__':
    main()
