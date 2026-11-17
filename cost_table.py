"""Week 5a: what the supervisor costs. Tokens per agent for the five eval requests.

    python cost_table.py           (saved to its own dated file in eval/runs/)
    python cost_table.py --save    (replaces eval/cost_table.json, which the README quotes)

Each of the five routing-eval requests is run all the way through the supervisor and its
worker, traced, and the tokens of every model call are added up per agent from the trace.

The one request that would save a run is refused automatically, as if the user had answered
"no", so this script never writes to RunBoard. That request therefore costs a little less
than a real save would. RunBoard must be running for the request that reads the top runs.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from agent import tracing
from agent.contracts import StructuredOutputError
from agent.mcp_bridge import confirm_writes, connect_mcp
from agent.supervisor import build_workers, run_supervisor
from mcp_demo import SERVER_DIR, runboard_server
from routing_eval import CASES

TABLE_FILE = Path(__file__).resolve().parent / 'eval' / 'cost_table.json'


def tokens(row):
    return row['input_tokens'] + row['output_tokens']


def measure(case, workers, client=None):
    """Run one request, traced, and return its cost as a row."""
    row = {'id': case['id'], 'expected': case['expected']}
    with tracing.start_trace(case['request']) as trace:
        try:
            decision, result = run_supervisor(case['request'], workers, client=client, verbose=False)
            row.update(routed_to=decision.worker, status=result.status)
        except (StructuredOutputError, RuntimeError) as error:
            row.update(routed_to=None, status=f'crashed: {error}')
    by_agent = tracing.tokens_by_agent(trace.spans)
    empty = {'calls': 0, 'input_tokens': 0, 'output_tokens': 0}
    row['trace_id'] = trace.trace_id
    row['supervisor'] = by_agent.get('supervisor', empty)
    # Everything that is not the supervisor is the worker (there is one worker per request).
    row['worker'] = {
        key: sum(agent[key] for name, agent in by_agent.items() if name != 'supervisor') for key in empty
    }
    row['tool_calls'] = sum(span.kind == 'tool' for span in trace.spans)
    return row


def table(rows):
    """The rows as text, with a total and the supervisor's share of the tokens."""
    lines = [f"{'case':<15} {'worker':<9} {'status':<11} {'supervisor':>10} {'worker':>8} {'total':>7} {'calls':>6} {'tools':>6}"]
    for row in rows:
        lines.append(
            f"{row['id']:<15} {str(row['routed_to']):<9} {row['status'][:11]:<11} "
            f"{tokens(row['supervisor']):>10} {tokens(row['worker']):>8} "
            f"{tokens(row['supervisor']) + tokens(row['worker']):>7} "
            f"{row['supervisor']['calls'] + row['worker']['calls']:>6} {row['tool_calls']:>6}"
        )
    supervisor = sum(tokens(row['supervisor']) for row in rows)
    worker = sum(tokens(row['worker']) for row in rows)
    calls = sum(row['supervisor']['calls'] + row['worker']['calls'] for row in rows)
    lines.append(f"{'TOTAL':<15} {'':<9} {'':<11} {supervisor:>10} {worker:>8} {supervisor + worker:>7} {calls:>6}")
    if supervisor + worker:
        lines.append(f'\nThe supervisor used {supervisor / (supervisor + worker):.0%} of the tokens.')
    return '\n'.join(lines)


def select_cases(ids):
    """The cases to run: all five, or only the ones named. An unknown name is an error."""
    if not ids:
        return CASES
    known = {case['id']: case for case in CASES}
    unknown = [name for name in ids if name not in known]
    if unknown:
        raise ValueError(f'Unknown case: {", ".join(unknown)}. The cases: {", ".join(known)}.')
    return [known[name] for name in ids]


def results_path(save, now=None):
    """An ordinary run gets its own dated file. Only --save replaces the committed table."""
    if save:
        return TABLE_FILE
    stamp = (now or datetime.now(timezone.utc)).strftime('%Y%m%d-%H%M%S')
    return TABLE_FILE.parent / 'runs' / f'cost-{stamp}.json'


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description='Tokens per agent for the five eval requests.')
    parser.add_argument('--save', action='store_true', help='Replace eval/cost_table.json.')
    parser.add_argument('--only', nargs='+', metavar='CASE', help='Run only these cases, for example: research-web tricky.')
    args = parser.parse_args()
    try:
        cases = select_cases(args.only)
    except ValueError as error:
        sys.exit(str(error))
    if not SERVER_DIR.is_dir():
        sys.exit(f'The runboard-mcp folder was not found at {SERVER_DIR}. Set RUNBOARD_MCP_DIR.')

    with connect_mcp('runboard', runboard_server()) as connection:
        # Every write is answered "no", so nothing is saved in RunBoard.
        refuse = confirm_writes(connection, ask=lambda question: 'n')
        workers = build_workers(connection, extra_runboard_hooks=[refuse])
        rows = []
        for case in cases:
            print(f"running {case['id']}...")
            rows.append(measure(case, workers))

    print('\n' + table(rows))
    path = results_path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2), encoding='utf-8')
    print(f'\nSaved to {path.relative_to(TABLE_FILE.parent.parent)}.')


if __name__ == '__main__':
    main()
