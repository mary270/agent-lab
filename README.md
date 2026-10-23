# Agent Lab

A research agent built by hand in Python with the Anthropic SDK, one feature at a time (week 4 of the Arbisoft internship, web track). No agent framework: the loop, the tools, the hooks and the memory are all written here, so each part can be explained.

## Progress
| Exercise | What it adds | Status |
|---|---|---|
| E1 | The raw tool loop with one tool (`get_current_time`) and `MAX_STEPS` | Done |
| E2 | Skill registry and web search | |
| E3 | Hooks: tool-call logging and a guard | |
| E4 | Memory: in-context, key-value, vector (ChromaDB) | |
| E5 | File-read plugin for .txt and .pdf | |
| E6 | Multi-step research demo and a LangChain comparison | |

## How the loop works (E1)
1. The question and the tool definitions are sent to Claude.
2. If Claude's answer has `stop_reason == "tool_use"`, it is asking for a tool. Claude never runs code: `agent/loop.py` runs the Python function and sends the result back as a `tool_result` block, linked to the request by `tool_use_id`.
3. This repeats until Claude answers with text. `MAX_STEPS = 8` stops the loop if it never does.
4. Tool errors (an unknown timezone, an unknown tool) are sent back with `is_error: true`, so the model can fix its call instead of the program crashing.

## Getting started
```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then put your Anthropic API key in .env
```

## Run it
```bash
python main.py "What time is it in Tokyo and London?"
python main.py --force-tool "What time is it in Tokyo?"
```
The second one forces a tool call on every turn, so the loop only ends at `MAX_STEPS`. Each turn prints who spoke and the content block types, for example `assistant: text, tool_use, tool_use`.

## Tests
```bash
python -m pytest
```
The tests use a fake client instead of Claude, so they need no API key and no network.

## Files
```
agent/tools.py   the tools: their definitions for Claude and their Python functions
agent/loop.py    the agent loop
main.py          ask a question from the terminal
tests/           tests with a fake client
prompts.md       every significant prompt, the result, and the AI's mistakes
```

## Secrets
The API key lives only in `.env`, which is in `.gitignore`. `.env.example` shows the names with no values.
