"""The web_search skill: the top results for a query (title, URL and snippet only).

SEARCH_MODE in .env picks where the results come from:
- mock (the default): saved results from mock_search.json. No key, no network, no quota,
  so tests and repeated demos are free.
- brave: the Brave Search API (needs BRAVE_API_KEY).
- serpapi: SerpAPI's Google results (needs SERPAPI_API_KEY; the free tier is about 250
  searches a month).

Live results are cached in .search_cache/, so asking the same thing twice costs one search.
Every failure (no key, timeout, 429, a bad answer) comes back as (message, True): the model
reads it as an error tool_result and can retry or answer without search. Nothing crashes.
"""

import hashlib
import json
import os
from pathlib import Path

import httpx

from ..registry import skill

MAX_RESULTS = 5
TIMEOUT_SECONDS = 10
MOCK_FILE = Path(__file__).with_name('mock_search.json')
CACHE_DIR = Path(__file__).resolve().parents[2] / '.search_cache'

PROVIDERS = {
    'brave': {
        'url': 'https://api.search.brave.com/res/v1/web/search',
        'key': 'BRAVE_API_KEY',
    },
    'serpapi': {
        'url': 'https://serpapi.com/search.json',
        'key': 'SERPAPI_API_KEY',
    },
}


@skill(
    description=(
        'Search the web and get the top results, each with a title, URL and short snippet. '
        'Use it for facts that may have changed recently or that you are not sure of, such as '
        'who holds a job now. Cite the URLs of the results you used in your answer.'
    ),
    input_schema={
        'type': 'object',
        'properties': {
            'query': {'type': 'string', 'description': 'What to search for, in a few words.'},
            'count': {
                'type': 'integer',
                'description': f'How many results to return, 1 to {MAX_RESULTS}. Default {MAX_RESULTS}.',
            },
        },
        'required': ['query'],
    },
)
def web_search(query, count=MAX_RESULTS):
    mode = os.environ.get('SEARCH_MODE', 'mock').strip().lower()
    return search(query, count, mode)


def search(query, count, mode, http=None):
    """The skill's work, with the mode and the HTTP client passed in so tests can choose them."""
    query = (query or '').strip()
    if not query:
        return 'The search query is empty.', True
    count = max(1, min(int(count or MAX_RESULTS), MAX_RESULTS))

    if mode == 'mock':
        return format_results(mock_results(query)[:count], 'mock')
    if mode not in PROVIDERS:
        return f'Unknown SEARCH_MODE "{mode}". Use mock, brave or serpapi.', True

    key = os.environ.get(PROVIDERS[mode]['key'], '').strip()
    if not key:
        return f'Web search is not set up: {PROVIDERS[mode]["key"]} is missing from .env.', True

    cached = read_cache(mode, query, count)
    if cached is not None:
        return format_results(cached, f'{mode}, cached')

    try:
        results = fetch(mode, query, count, key, http or httpx.Client(timeout=TIMEOUT_SECONDS))
    except httpx.TimeoutException:
        return f'The search timed out after {TIMEOUT_SECONDS} seconds. Try again or answer without it.', True
    except httpx.HTTPStatusError as error:
        status = error.response.status_code
        if status == 429:
            return 'The search quota or rate limit was hit (429). Do not search again now.', True
        if status in (401, 403):
            return f'The search API refused the key ({status}).', True
        return f'The search API answered with an error ({status}).', True
    except (httpx.HTTPError, ValueError, KeyError) as error:
        return f'The search failed: {type(error).__name__}.', True

    write_cache(mode, query, count, results)
    return format_results(results, mode)


def fetch(mode, query, count, key, http):
    """One request to the provider. Returns [{title, url, snippet}, ...]."""
    if mode == 'brave':
        response = http.get(
            PROVIDERS['brave']['url'],
            params={'q': query, 'count': count},
            headers={'X-Subscription-Token': key, 'Accept': 'application/json'},
        )
        response.raise_for_status()
        items = response.json().get('web', {}).get('results', [])
        rows = [(i.get('title'), i.get('url'), i.get('description')) for i in items]
    else:
        response = http.get(
            PROVIDERS['serpapi']['url'],
            params={'engine': 'google', 'q': query, 'num': count, 'api_key': key},
        )
        response.raise_for_status()
        items = response.json().get('organic_results', [])
        rows = [(i.get('title'), i.get('link'), i.get('snippet')) for i in items]
    return [{'title': t or '', 'url': u or '', 'snippet': s or ''} for t, u, s in rows][:count]


def mock_results(query):
    """Saved results whose keywords all appear in the query, or nothing."""
    words = query.lower()
    for entry in json.loads(MOCK_FILE.read_text(encoding='utf-8')):
        if all(keyword in words for keyword in entry['keywords']):
            return entry['results']
    return []


def format_results(results, source):
    """Numbered results as plain text: what the model sees in the tool_result."""
    if not results:
        return f'No results found ({source}).', False
    lines = [f'Search results ({source}):']
    for number, r in enumerate(results, start=1):
        lines.append(f"{number}. {r['title']}\n   {r['url']}\n   {r['snippet']}")
    return '\n'.join(lines), False


def cache_path(mode, query, count):
    digest = hashlib.sha256(f'{mode}|{query.lower()}|{count}'.encode()).hexdigest()[:16]
    return CACHE_DIR / f'{digest}.json'


def read_cache(mode, query, count):
    path = cache_path(mode, query, count)
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def write_cache(mode, query, count, results):
    CACHE_DIR.mkdir(exist_ok=True)
    cache_path(mode, query, count).write_text(json.dumps(results, indent=2), encoding='utf-8')
