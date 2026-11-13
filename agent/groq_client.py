"""Lets the loop run on Groq's free tier instead of Claude.

The loop speaks Anthropic's format (tool_use and tool_result blocks, stop_reason). Groq speaks
OpenAI's format (tool_calls, role "tool", finish_reason). This adapter has the same
client.messages.create(...) call as the Anthropic SDK and translates both ways, so the loop,
the skills and the hooks do not need to know which model they are talking to.
"""

import json
import os
import time
from types import SimpleNamespace

import httpx

URL = 'https://api.groq.com/openai/v1/chat/completions'
# The 20b model looped on multi-step questions, so the default is the larger one.
DEFAULT_MODEL = 'openai/gpt-oss-120b'
TIMEOUT_SECONDS = 60
MAX_RETRIES = 3  # the free tier allows only a few thousand tokens a minute
MAX_WAIT_SECONDS = 30  # a longer wait means a daily limit, so retrying will not help


def to_groq_tools(tools):
    return [
        {
            'type': 'function',
            'function': {
                'name': tool['name'],
                'description': tool['description'],
                'parameters': tool['input_schema'],
            },
        }
        for tool in tools
    ]


def to_groq_messages(messages):
    """Anthropic's conversation as OpenAI's. One tool_result block becomes one "tool" message."""
    converted = []
    for message in messages:
        content = message['content']
        if isinstance(content, str):
            converted.append({'role': message['role'], 'content': content})
        elif message['role'] == 'assistant':
            text = ''.join(block.text for block in content if block.type == 'text')
            calls = [
                {
                    'id': block.id,
                    'type': 'function',
                    'function': {'name': block.name, 'arguments': json.dumps(block.input)},
                }
                for block in content
                if block.type == 'tool_use'
            ]
            converted.append({'role': 'assistant', 'content': text or None, **({'tool_calls': calls} if calls else {})})
        else:
            for result in content:
                # OpenAI's format has no is_error field, so the model reads it in the text.
                prefix = 'Error: ' if result.get('is_error') else ''
                converted.append(
                    {'role': 'tool', 'tool_call_id': result['tool_use_id'], 'content': prefix + result['content']}
                )
    return converted


def to_anthropic_response(data):
    """Groq's answer as the shape the loop reads: stop_reason and content blocks."""
    message = data['choices'][0]['message']
    content = []
    if message.get('content'):
        content.append(SimpleNamespace(type='text', text=message['content']))
    for call in message.get('tool_calls') or []:
        try:
            arguments = json.loads(call['function']['arguments'] or '{}')
        except ValueError:
            arguments = {}  # run_skill then sends "Bad arguments" back to the model
        content.append(SimpleNamespace(type='tool_use', id=call['id'], name=call['function']['name'], input=arguments))
    has_calls = any(block.type == 'tool_use' for block in content)
    # Token counts under Anthropic's names, so tracing reads them the same from both
    # providers. Groq calls them prompt_tokens and completion_tokens.
    counts = data.get('usage') or {}
    usage = SimpleNamespace(
        input_tokens=counts.get('prompt_tokens', 0), output_tokens=counts.get('completion_tokens', 0)
    )
    return SimpleNamespace(stop_reason='tool_use' if has_calls else 'end_turn', content=content, usage=usage)


class GroqClient:
    """client.messages.create(...), like the Anthropic SDK, on Groq."""

    def __init__(self, http=None, sleep=time.sleep):
        self.key = os.environ.get('GROQ_API_KEY', '').strip()
        if not self.key:
            raise RuntimeError('GROQ_API_KEY is missing from .env.')
        self.model = os.environ.get('GROQ_MODEL', '').strip() or DEFAULT_MODEL
        self.http = http or httpx.Client(timeout=TIMEOUT_SECONDS)
        self.sleep = sleep
        self.messages = self

    def create(self, max_tokens, tools, messages, system=None, tool_choice=None, **_):
        body = {
            'model': self.model,
            'max_tokens': max_tokens,
            'messages': ([{'role': 'system', 'content': system}] if system else []) + to_groq_messages(messages),
        }
        if tools:
            body['tools'] = to_groq_tools(tools)
        if tool_choice:
            body['tool_choice'] = {'type': 'function', 'function': {'name': tool_choice['name']}}
        response = self.post(body)
        if response.status_code != 200:
            raise RuntimeError(f'Groq answered {response.status_code}: {response.text[:300]}')
        return to_anthropic_response(response.json())

    def post(self, body):
        """Send the request, waiting and trying again when Groq says the limit was hit."""
        for attempt in range(MAX_RETRIES + 1):
            response = self.http.post(URL, json=body, headers={'Authorization': f'Bearer {self.key}'})
            wait = float(response.headers.get('retry-after', 2 ** attempt))
            # tool_use_failed: the model wrote a bad tool call. Asking again usually works.
            bad_tool_call = response.status_code == 400 and 'tool_use_failed' in response.text
            retry = response.status_code == 429 or bad_tool_call
            if not retry or attempt == MAX_RETRIES or wait > MAX_WAIT_SECONDS:
                return response
            self.sleep(wait)
