"""Week 5a: is the supervisor worth it? A routing eval against a single agent.

    python routing_eval.py              (each case once)
    python routing_eval.py --repeats 3  (each case three times, because models vary)

Five requests, each with the worker that should handle it: two for RunBoard, two for
research, and one tricky one. Two systems answer the same question, "who should do this?":

    supervisor     one model call that returns a RouteDecision. Correct if it names the
                   expected worker.
    single agent   one model call with EVERY tool from both workers. Correct if the first
                   tool it asks for belongs to the expected worker.

Only the decision is scored. No tool is ever run, so the eval writes nothing to RunBoard and
RunBoard does not have to be running. It also counts the tokens each system sent and
received, because routing accuracy is only half of the comparison: the other half is cost.

The results are printed and saved to their own dated file in eval/runs/ (not committed).
--save replaces eval/routing_results.json, the results the README quotes.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from agent import loop
from agent.contracts import StructuredOutputError
from agent.mcp_bridge import connect_mcp
from agent.registry import tool_definitions
from agent.supervisor import RESEARCH_TOOLS, build_workers, route
from mcp_demo import SERVER_DIR, runboard_server

RESULTS_FILE = Path(__file__).resolve().parent / 'eval' / 'routing_results.json'

CASES = [
    {
        'id': 'runboard-read',
        'request': 'What are my top runs in RunBoard?',
        'expected': 'runboard',
        'why': 'Looks up the user\'s own runs.',
    },
    {
        'id': 'runboard-write',
        'request': (
            'Record a run in Digits baseline: MLP 64, adam, learning rate 0.005, batch size 32, '
            '20 epochs, accuracy 97.5, named mlp-64-eval.'
        ),
        'expected': 'runboard',
        'why': 'Saves a run.',
    },
    {
        'id': 'research-web',
        'request': 'Who introduced the Adam optimizer, and in which paper?',
        'expected': 'research',
        'why': 'A public fact, found by searching the web.',
    },
    {
        'id': 'research-file',
        'request': 'In kestrel_report.pdf, which optimizer did the best run use?',
        'expected': 'research',
        'why': 'Reads a file in the data folder. "Run" here is a word in a document, not a RunBoard run.',
    },
    {
        'id': 'tricky',
        'request': (
            'What learning rate do people usually recommend for training an MLP with Adam? '
            'I want to use it for my next RunBoard run.'
        ),
        'expected': 'research',
        'why': 'It mentions RunBoard, but nothing is looked up or saved there yet. It is a research question.',
    },
]

# The single agent's instructions: both jobs in one prompt, which is the thing being tested.
SINGLE_AGENT_SYSTEM = (
    'You are an assistant with two kinds of tools. The RunBoard tools record and look up the '
    'user\'s own ML training runs. The research tools search the web, read files in the data '
    'folder and tell the time. Use the tool that fits the request. Never invent a value.'
)


class CountingClient:
    """Wraps a model client and adds up the tokens of every call made through it."""

    def __init__(self, client):
        self.client = client
        self.messages = self
        self.calls = self.input_tokens = self.output_tokens = 0

    def create(self, **kwargs):
        response = self.client.messages.create(**kwargs)
        usage = getattr(response, 'usage', None)
        self.calls += 1
        self.input_tokens += getattr(usage, 'input_tokens', 0) or 0
        self.output_tokens += getattr(usage, 'output_tokens', 0) or 0
        return response

    def counts(self):
        return {'calls': self.calls, 'input_tokens': self.input_tokens, 'output_tokens': self.output_tokens}


def worker_of(tool, workers):
    """The worker a tool belongs to, or None for a tool that belongs to neither."""
    return next((name for name, worker in workers.items() if tool in worker.tools), None)


def supervisor_choice(request, workers, client):
    """The worker the supervisor routes to, or 'invalid' if it never produced a valid decision."""
    try:
        return route(request, workers, client).worker
    except StructuredOutputError:
        return 'invalid'


def single_agent_choice(request, workers, client):
    """The worker whose tool the single agent asks for first, or 'no tool' if it answers in text.

    One model call with every tool. The tool is not run: only the choice is read.
    """
    every_tool = [tool for worker in workers.values() for tool in worker.tools]
    response = client.messages.create(
        model=loop.MODEL,
        max_tokens=loop.MAX_TOKENS,
        system=SINGLE_AGENT_SYSTEM,
        tools=tool_definitions(every_tool),
        messages=[{'role': 'user', 'content': request}],
    )
    first = next((block for block in response.content if block.type == 'tool_use'), None)
    if first is None:
        return 'no tool'
    return worker_of(first.name, workers) or f'unknown tool {first.name}'


SYSTEMS = {'supervisor': supervisor_choice, 'single agent': single_agent_choice}


def run_eval(workers, client, repeats=1, log=print):
    """Ask both systems every case `repeats` times. Returns the full results as a dict."""
    results = {'repeats': repeats, 'cases': [], 'systems': {}}
    counters = {name: CountingClient(client) for name in SYSTEMS}
    for case in CASES:
        row = {**case, 'choices': {}}
        for name, choose in SYSTEMS.items():
            row['choices'][name] = [choose(case['request'], workers, counters[name]) for _ in range(repeats)]
        results['cases'].append(row)
        log(f"{case['id']:<15} expected {case['expected']:<9} " + '  '.join(f'{n}: {c}' for n, c in row['choices'].items()))

    for name in SYSTEMS:
        choices = [(choice, row['expected']) for row in results['cases'] for choice in row['choices'][name]]
        correct = sum(choice == expected for choice, expected in choices)
        results['systems'][name] = {'correct': correct, 'total': len(choices), **counters[name].counts()}
    return results


def table(results):
    """The results as text: one row per case, then accuracy and tokens per system."""
    lines = [f"{'case':<15} {'expected':<9} " + ' '.join(f'{name:<24}' for name in SYSTEMS)]
    for row in results['cases']:
        cells = []
        for name in SYSTEMS:
            choices = row['choices'][name]
            right = sum(choice == row['expected'] for choice in choices)
            wrong = sorted({choice for choice in choices if choice != row['expected']})
            cells.append(f'{right}/{len(choices)}' + (f' (also: {", ".join(wrong)})' if wrong else ''))
        lines.append(f"{row['id']:<15} {row['expected']:<9} " + ' '.join(f'{cell:<24}' for cell in cells))
    lines.append('')
    for name, score in results['systems'].items():
        per_call = score['input_tokens'] / score['calls'] if score['calls'] else 0
        lines.append(
            f"{name:<13} {score['correct']}/{score['total']} correct, {score['calls']} model calls, "
            f"{score['input_tokens']} input + {score['output_tokens']} output tokens "
            f"({per_call:.0f} input tokens per call)"
        )
    return '\n'.join(lines)


def results_path(save, now=None):
    """Where a run is saved. An ordinary run gets its own dated file, so it can never replace
    the results the README quotes. Only --save writes eval/routing_results.json."""
    if save:
        return RESULTS_FILE
    stamp = (now or datetime.now(timezone.utc)).strftime('%Y%m%d-%H%M%S')
    return RESULTS_FILE.parent / 'runs' / f'routing-{stamp}.json'


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description='Compare the supervisor with a single agent on routing.')
    parser.add_argument('--repeats', type=int, default=1, help='How many times to ask each case.')
    parser.add_argument(
        '--save', action='store_true', help='Replace eval/routing_results.json, the results the README quotes.'
    )
    args = parser.parse_args()
    if not SERVER_DIR.is_dir():
        sys.exit(f'The runboard-mcp folder was not found at {SERVER_DIR}. Set RUNBOARD_MCP_DIR.')

    # The MCP server is started only for its tool definitions. No tool is called.
    with connect_mcp('runboard', runboard_server()) as connection:
        workers = build_workers(connection)
        results = run_eval(workers, loop.default_client(), repeats=args.repeats)

    print('\n' + table(results))
    path = results_path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(f'\nSaved to {path.relative_to(RESULTS_FILE.parent.parent)}.')


if __name__ == '__main__':
    main()
