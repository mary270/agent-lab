"""Week 5a: show a saved trace as a tree, with the tokens each agent used.

    python trace_view.py               (the most recent trace)
    python trace_view.py 3f2a...       (one trace, by its id or the start of its id)
    python trace_view.py --list        (every trace in the file, newest last)

Traces are written to logs/traces.jsonl by agent/tracing.py whenever supervisor_demo.py
runs. This script only reads that file, so it works with no model, key or server.
"""

import json
import sys

from agent import tracing


def all_traces():
    """Every trace in the file: (trace_id, start time, request text), oldest first."""
    if not tracing.TRACE_FILE.exists():
        return []
    spans = [json.loads(line) for line in tracing.TRACE_FILE.read_text(encoding='utf-8').splitlines() if line.strip()]
    roots = [span for span in spans if span['parent_id'] is None]
    roots.sort(key=lambda span: span['start_time'])
    return [(span['trace_id'], span['start_time'], span['attributes'].get('request.text', '')) for span in roots]


def find(prefix):
    """The full id of the trace whose id starts with `prefix`, or None."""
    return next((trace_id for trace_id, _, _ in all_traces() if trace_id.startswith(prefix)), None)


def show(trace_id=None):
    spans = tracing.read_spans(trace_id)
    if not spans:
        return 'No trace found. Run supervisor_demo.py first.'
    root = next((span for span in spans if span['parent_id'] is None), None)
    lines = [f"Trace {spans[0]['trace_id']}"]
    if root:
        lines.append(f"Request: {root['attributes'].get('request.text', '')}")
    lines += ['', tracing.tree(spans), '']
    for agent, row in tracing.tokens_by_agent(spans).items():
        lines.append(
            f"{agent:<11} {row['calls']} model calls, {row['input_tokens']} in + {row['output_tokens']} out tokens"
        )
    return '\n'.join(lines)


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    argument = sys.argv[1] if len(sys.argv) > 1 else None
    if argument == '--list':
        for trace_id, started, request in all_traces():
            print(f'{trace_id[:12]}  {started}  {request[:70]}')
        return
    if argument:
        trace_id = find(argument)
        if trace_id is None:
            sys.exit(f'No trace starts with "{argument}". Try: python trace_view.py --list')
        print(show(trace_id))
        return
    print(show())


if __name__ == '__main__':
    main()
