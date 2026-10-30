"""E1: the agent loop, written by hand with the Anthropic SDK. No framework.

An agent is a model and tools in a loop:

1. Send the conversation and the tool definitions to Claude.
2. If Claude answers with stop_reason "tool_use", it is asking us to run a tool. Run it,
   add the result to the conversation as a tool_result block, and go back to 1.
3. Otherwise Claude is done: its text is the answer.

MAX_STEPS makes sure the loop always ends, even if the model keeps asking for tools.

E2: the tools come from the skill registry (agent/registry.py) instead of a hand-written list.
E3: every tool call goes through the pre and post hooks (agent/hooks.py).
"""

import os
import time
from datetime import datetime, timezone

from anthropic import Anthropic
from dotenv import load_dotenv

from . import skills  # noqa: F401  (registers every skill)
from .groq_client import GroqClient
from .hooks import DEFAULT_POST_HOOKS, DEFAULT_PRE_HOOKS, ToolEvent, run_post_hooks, run_pre_hooks
from .registry import run_skill, tool_definitions

load_dotenv()  # reads the API keys, MODEL and SEARCH_MODE from .env, which git never sees

MODEL = os.environ.get('MODEL', 'claude-haiku-5-5')  # a cheap model while developing
PROVIDER = os.environ.get('PROVIDER', 'anthropic').strip().lower()  # anthropic or groq
MAX_STEPS = 8
MAX_TOKENS = 1024
SYSTEM = (
    'When you use web_search, end your answer with a Sources list giving the full URL of each '
    'result you used. Write the URLs out in full, not as footnote marks.'
)


def describe(message):
    """One line per turn: who spoke and which kinds of content blocks it held."""
    content = message['content']
    if isinstance(content, str):
        kinds = ['text']
    else:
        kinds = [block['type'] if isinstance(block, dict) else block.type for block in content]
    return f"{message['role']:>9}: {', '.join(kinds)}"


def run_tool(block, pre_hooks=DEFAULT_PRE_HOOKS, post_hooks=DEFAULT_POST_HOOKS):
    """Run the tool Claude asked for through the hooks, and wrap the answer as a tool_result."""
    started_at = datetime.now(timezone.utc).isoformat(timespec='milliseconds')
    timer = time.perf_counter()
    refusal = run_pre_hooks(pre_hooks, block.name, block.input)
    if refusal:
        output, is_error = refusal, True
    else:
        output, is_error = run_skill(block.name, block.input)
    duration_ms = (time.perf_counter() - timer) * 1000
    event = ToolEvent(block.name, block.input, started_at, duration_ms, output, is_error, bool(refusal))
    run_post_hooks(post_hooks, event)
    # tool_use_id links the result to the request, so Claude knows which call it answers.
    return {'type': 'tool_result', 'tool_use_id': block.id, 'content': output, 'is_error': is_error}


def default_client():
    return GroqClient() if PROVIDER == 'groq' else Anthropic()


def run_agent(
    question,
    client=None,
    tool_choice=None,
    max_steps=MAX_STEPS,
    verbose=True,
    pre_tool_hooks=DEFAULT_PRE_HOOKS,
    post_tool_hooks=DEFAULT_POST_HOOKS,
):
    """Ask a question and let Claude use the tools until it answers. Returns the answer.

    tool_choice={'type': 'tool', 'name': ...} forces a tool call on every turn. It is only
    here to show that MAX_STEPS stops a loop that would never end on its own.
    """
    client = client or default_client()
    messages = [{'role': 'user', 'content': question}]
    log = print if verbose else (lambda *args: None)
    log(describe(messages[0]))

    for step in range(1, max_steps + 1):
        options = {'tool_choice': tool_choice} if tool_choice else {}
        response = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM,
            tools=tool_definitions(),
            messages=messages,
            **options,
        )
        # Claude's reply goes into the conversation as it is, tool_use blocks included.
        messages.append({'role': 'assistant', 'content': response.content})
        log(describe(messages[-1]) + f'   (step {step}, stop_reason={response.stop_reason})')

        if response.stop_reason != 'tool_use':
            return ''.join(block.text for block in response.content if block.type == 'text')

        results = []
        for block in response.content:
            if block.type == 'tool_use':
                log(f'           -> {block.name}({block.input})')
                result = run_tool(block, pre_tool_hooks, post_tool_hooks)
                log(f"           <- {result['content']}")
                results.append(result)
        # Tool results are sent back as a user message: they are what "the world" says.
        messages.append({'role': 'user', 'content': results})
        log(describe(messages[-1]))

    return f'Stopped after {max_steps} steps without a final answer (MAX_STEPS).'
