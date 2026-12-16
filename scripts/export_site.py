"""Make site/traces.json from logs/traces.jsonl, for the trace viewer page (site/index.html).

    python scripts/export_site.py

The page is static: it only reads this file, so it runs on Netlify with no model, key or
server. Only what the trace already holds goes in (the request, agents, model, tokens,
timing, tool names and arguments, errors); answers are not part of a trace.
"""

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / 'logs' / 'traces.jsonl'
TARGET = ROOT / 'site' / 'traces.json'


def short_span(span):
    a = span['attributes']
    return {
        'id': span['span_id'],
        'parent': span['parent_id'],
        'kind': span['kind'],
        'name': span['name'],
        'agent': a.get('gen_ai.agent.name'),
        'start': span['start_time'],
        'ms': round(span['duration_ms'], 1),
        'model': a.get('gen_ai.request.model'),
        'in': a.get('gen_ai.usage.input_tokens'),
        'out': a.get('gen_ai.usage.output_tokens'),
        'finish': (a.get('gen_ai.response.finish_reasons') or [None])[0],
        'tool': a.get('gen_ai.tool.name'),
        'args': a.get('gen_ai.tool.call.arguments'),
        'size': a.get('tool.result.size'),
        'blocked': a.get('tool.blocked'),
        'error': a.get('error.message') or a.get('error.type'),
    }


def main():
    spans = [json.loads(line) for line in SOURCE.read_text(encoding='utf-8').splitlines() if line.strip()]
    by_trace = defaultdict(list)
    for span in spans:
        by_trace[span['trace_id']].append(short_span(span))

    traces = []
    for trace_id, items in by_trace.items():
        items.sort(key=lambda s: s['start'])
        root = next(s for s in items if s['parent'] is None)
        llm = [s for s in items if s['kind'] == 'llm']
        tools = [s for s in items if s['kind'] == 'tool']
        root_span = next(s for s in spans if s['span_id'] == root['id'])
        traces.append({
            'id': trace_id,
            'start': root['start'],
            'request': root_span['attributes'].get('request.text', ''),
            'ms': root['ms'],
            'model_calls': len(llm),
            'tool_calls': len(tools),
            'tokens_in': sum(s['in'] or 0 for s in llm),
            'tokens_out': sum(s['out'] or 0 for s in llm),
            'errors': sum(1 for s in items if s['error'] and s['kind'] in ('llm', 'tool')),  # where it failed, not each parent
            'spans': items,
        })
    traces.sort(key=lambda t: t['start'], reverse=True)
    TARGET.parent.mkdir(exist_ok=True)
    TARGET.write_text(json.dumps(traces, ensure_ascii=False), encoding='utf-8')
    print(f'{len(traces)} traces, {len(spans)} spans -> {TARGET.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
