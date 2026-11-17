"""Week 5a: break one tool on purpose, then find the fault from the trace and a replay.

    python broken_tool_demo.py

The bug is a classic one: the tool's definition tells the model the argument is called
"timezone", but the function behind it was changed to expect "tz". Nothing crashes. The
model does everything right, the call fails, and the agent gives a poor answer. From the
answer alone it looks as if the model is at fault.

The script runs one request through the supervisor with the tool broken, then shows the two
things that find the bug:

1. The trace: which span is marked ERROR, and its error message.
2. A replay: the same conversation with a good tool result in place of the failed one. If
   the model then answers correctly, the model was fine and the tool is to blame.

The tool is only broken inside this script, and it is put back at the end.
"""

import sys
from contextlib import contextmanager
from dataclasses import replace

import replay
from agent import loop, tracing, transcripts
from agent.contracts import StructuredOutputError
from agent.mcp_bridge import connect_mcp
from agent.registry import SKILLS
from agent.supervisor import build_workers, run_supervisor
from mcp_demo import SERVER_DIR, runboard_server

REQUEST = 'What time is it in Tokyo right now?'
BROKEN_TOOL = 'get_current_time'
GOOD_RESULT = 'Monday 16 November 2026, 21:30:00 (JST, UTC+0900)'


@contextmanager
def wrong_argument_name(tool, new_name='tz'):
    """Break a skill for the length of the block: its function now expects another argument name.

    The definition sent to the model is not changed, so the model keeps sending the old name.
    """
    original = SKILLS[tool]

    # exec builds "def function(tz): ...", a function whose one argument has the new name.
    # Called with timezone=..., Python itself raises the TypeError, as a real rename would.
    namespace = {'original': original.function}
    exec(f'def function({new_name}):\n    return original({new_name})', namespace)

    SKILLS[tool] = replace(original, function=namespace['function'])
    try:
        yield
    finally:
        SKILLS[tool] = original


def failed_tool_spans(spans):
    """The tool spans marked as errors: where the trace says to look."""
    return [span for span in spans if span.kind == 'tool' and span.status == 'error']


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    if not SERVER_DIR.is_dir():
        sys.exit(f'The runboard-mcp folder was not found at {SERVER_DIR}. Set RUNBOARD_MCP_DIR.')

    print(f'=== {REQUEST}   (with {BROKEN_TOOL} broken on purpose)\n')
    crash = None
    with connect_mcp('runboard', runboard_server()) as connection, wrong_argument_name(BROKEN_TOOL):
        workers = build_workers(connection)
        with tracing.start_trace(REQUEST) as trace:
            try:
                _, result = run_supervisor(REQUEST, workers, verbose=False)
            except (StructuredOutputError, RuntimeError) as error:
                # A crash is a result too. The spans and the transcript up to it are saved,
                # which is exactly when a trace is most useful.
                crash = error

    if crash:
        print(f'The request crashed: {str(crash)[:300]}\n')
    else:
        print(f'Status:  {result.status}')
        print(f'Summary: {result.summary}\n')

    print('1. The trace\n')
    print(tracing.tree(trace.spans))
    failed = failed_tool_spans(trace.spans)
    if not failed:
        sys.exit('\nNo tool span failed, so there is nothing to find. The model may not have called the tool.')
    first = min(failed, key=lambda span: span.start_time)
    print(f'\n{len(failed)} tool call(s) failed. The first:')
    print(f"   tool:      {first.attributes['gen_ai.tool.name']}")
    print(f"   agent:     {first.attributes['gen_ai.agent.name']}")
    print(f"   arguments: {first.attributes['gen_ai.tool.call.arguments']}")
    print(f"   error:     {first.attributes['error.message']}")

    print('\n2. The replay\n')
    transcript = transcripts.load(transcripts.path_for(trace.trace_id, first.attributes['gen_ai.agent.name']))
    print(f'The same conversation up to step 1, with a good result in place of the error:\n   {GOOD_RESULT}\n')
    move = replay.replay(transcript, 1, loop.default_client(), result=GOOD_RESULT)
    print(replay.describe_move(move))

    print(
        '\nReading it: the first fault is in the tool. The model sent the argument its definition '
        'asked for, the function refused it, and the error names the cause. With a good result the '
        'model answers, so fix the tool first. The model did not handle the failure well either: '
        'instead of telling the user the tool had failed, it sent malformed tool calls until Groq '
        'rejected them. That is a separate problem, and it needs its own rule.'
    )


if __name__ == '__main__':
    main()
