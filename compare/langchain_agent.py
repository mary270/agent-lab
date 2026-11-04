"""E6: the search and file part rebuilt with LangChain's create_agent, to compare with agent/loop.py.

    pip install -r compare/requirements.txt
    python -m compare.langchain_agent "In kestrel_report.pdf, which optimizer did the best run use?"

It reuses my two skill functions, so the only difference is who runs the loop. It reads the same
.env. LangChain calls the tools directly, so my hooks do not run: the guard is called by hand
below, and these calls are not in logs/tool_calls.jsonl.
"""

import os
import sys
import time

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_groq import ChatGroq

from agent.groq_client import DEFAULT_MODEL
from agent.hooks import guard_data_folder
from agent.loop import SYSTEM
from agent.skills.files import read_file as read_file_skill
from agent.skills.search import web_search as web_search_skill

load_dotenv('.env')


@tool
def web_search(query: str) -> str:
    """Search the web and get the top results, each with a title, URL and short snippet."""
    return web_search_skill(query)[0]


@tool
def read_file(path: str, page: int | None = None) -> str:
    """Read a .txt or .pdf file from the data folder. Use page to read one page of a PDF."""
    # LangChain knows nothing about my hooks, so the guard has to be called by hand here.
    refusal = guard_data_folder('read_file', {'path': path})
    return refusal or read_file_skill(path, page=page)[0]


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    model = ChatGroq(model=os.environ.get('GROQ_MODEL') or DEFAULT_MODEL, max_retries=3)
    agent = create_agent(model, tools=[web_search, read_file], system_prompt=SYSTEM)

    started = time.perf_counter()
    result = agent.invoke({'messages': [('user', sys.argv[1])]})
    seconds = time.perf_counter() - started

    calls = [call['name'] for m in result['messages'] for call in getattr(m, 'tool_calls', None) or []]
    print('Tools used:', ', '.join(calls) or 'none')
    print(f'Seconds: {seconds:.1f}')
    print('\nAnswer:', result['messages'][-1].content)


if __name__ == '__main__':
    main()
