"""Week 5a: a supervisor routing a request to one of two workers.

    python supervisor_demo.py "What are my top runs in RunBoard?"
    python supervisor_demo.py "Who introduced the Adam optimizer, and in which paper?"
    python supervisor_demo.py "Record a run in Digits baseline: MLP 64, adam, learning rate 0.005, \
batch size 32, 20 epochs, accuracy 97.5, named mlp-64-from-supervisor."

The supervisor chooses a worker and writes its task (a RouteDecision). The worker does the
task with its own tools and reports back (a WorkerResult). Before it runs: start RunBoard,
and put a RunBoard API key in runboard-mcp/.env.
"""

import sys

from agent import tracing
from agent.contracts import StructuredOutputError
from agent.mcp_bridge import confirm_writes, connect_mcp
from agent.supervisor import build_workers, run_supervisor
from mcp_demo import SERVER_DIR, runboard_server


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    request = ' '.join(sys.argv[1:])
    if not request:
        sys.exit('Give a request, for example: python supervisor_demo.py "What are my top runs in RunBoard?"')
    if not SERVER_DIR.is_dir():
        sys.exit(f'The runboard-mcp folder was not found at {SERVER_DIR}. Set RUNBOARD_MCP_DIR.')

    with connect_mcp('runboard', runboard_server()) as connection:
        # Only the RunBoard worker can write, so only it gets the "ask first" hook.
        workers = build_workers(connection, extra_runboard_hooks=[confirm_writes(connection)])
        print(f'=== {request}\n')
        # The trace is started here, so that this script can print it afterwards.
        crash = None
        with tracing.start_trace(request) as trace:
            try:
                decision, result = run_supervisor(request, workers)
            except (StructuredOutputError, RuntimeError) as error:
                crash = error

    # Exiting happens out here, after the MCP connection has closed cleanly. sys.exit()
    # inside the "with" was turned into a long ExceptionGroup traceback by the connection.
    if crash:
        print(f'\nThe request failed: {crash}\n\nTrace {trace.trace_id}, up to the failure:\n')
        print(tracing.tree(trace.spans))
        sys.exit(1)

    print(f'\nRouted to: {decision.worker}')
    print(f'Status:    {result.status}')
    print(f'Summary:   {result.summary}')
    if result.artifacts:
        print('Artifacts: ' + ', '.join(result.artifacts))

    print(f'\nTrace {trace.trace_id}:\n')
    print(tracing.tree(trace.spans))
    print()
    for agent, row in tracing.tokens_by_agent(trace.spans).items():
        print(f"{agent:<11} {row['calls']} model calls, {row['input_tokens']} in + {row['output_tokens']} out tokens")
    print('\nSaved in logs/traces.jsonl. Show it again with: python trace_view.py')


if __name__ == '__main__':
    main()
