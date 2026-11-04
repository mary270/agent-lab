"""E6: the multi-hop research demo. Three questions, each needing a file, a web search and a
remembered fact.

    python demo.py

It saves the remembered facts first, as if I had told the agent in an earlier session, then
runs each question and reports the tools it used. check() only looks for the expected words,
so read the answers too. SEARCH_MODE in .env decides whether the search is mock or live.
"""

import json
import os
import sys
import unicodedata

from agent import hooks
from agent.loop import run_agent
from agent.skills.memory import notes_collection, remember

FACTS = {'target company': 'Cohere', 'lab start year': '2020'}
NOTE = 'My supervisor prefers the Adam optimizer for image classifiers.'

QUESTIONS = [
    {
        'question': (
            'In kestrel_report.pdf, which optimizer did the best run use? Is it the same one my '
            'supervisor prefers, according to my notes? Which paper introduced the optimizer in '
            'the report, and who wrote it?'
        ),
        'expected': ['AdamW', 'Loshchilov'],
    },
    {
        'question': (
            'notes.txt names the paper that introduced the Transformer. Did any of its authors '
            'co-found the target company I saved in my memory? If so, who?'
        ),
        'expected': ['Cohere', 'Gomez'],
    },
    {
        'question': (
            'Page 2 of kestrel_report.pdf names an audio representation. Who proposed the scale it '
            'is based on, and in what year? How many years before my lab start year was that?'
        ),
        'expected': ['Stevens', '1937', '83'],
    },
]


def check(answer, expected):
    """The expected words that are missing from the answer. Accents do not count: Gómez is Gomez."""
    plain = ''.join(c for c in unicodedata.normalize('NFD', answer.lower()) if not unicodedata.combining(c))
    return [word for word in expected if word.lower() not in plain]


def tools_used(lines_before):
    """The tools called since the log had this many lines."""
    if not hooks.LOG_FILE.exists():
        return []
    lines = hooks.LOG_FILE.read_text(encoding='utf-8').splitlines()[lines_before:]
    return [json.loads(line)['tool'] for line in lines]


def log_length():
    return len(hooks.LOG_FILE.read_text(encoding='utf-8').splitlines()) if hooks.LOG_FILE.exists() else 0


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    print(f"Search mode: {os.environ.get('SEARCH_MODE', 'mock')}\n")
    for key, value in FACTS.items():
        remember(key, value)
    notes_collection().upsert(ids=['demo-supervisor-note'], documents=[NOTE])  # safe to run twice

    passed = 0
    for number, item in enumerate(QUESTIONS, start=1):
        print(f"\n=== Question {number}: {item['question']}\n")
        before = log_length()
        try:
            answer = run_agent(item['question'])
        except RuntimeError as error:  # one failed question should not stop the demo
            print(f'This question failed: {error}')
            continue
        tools = tools_used(before)
        missing = check(answer, item['expected'])
        enough_tools = len(set(tools)) >= 2
        print('\nAnswer:', answer)
        print(f'\nTools used: {", ".join(tools) or "none"}')
        print(f'Expected words missing: {", ".join(missing) or "none"}')
        passed += not missing and enough_tools

    print(f'\n{passed} of {len(QUESTIONS)} questions passed. The full log is in logs/tool_calls.jsonl.')


if __name__ == '__main__':
    main()
