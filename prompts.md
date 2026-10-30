# Prompts log

Every significant prompt I used, what came back, and what I changed. When the AI was wrong, I write down why.

## E1: The raw tool loop

### 2026-10-23: building the loop
- **Tool:** Claude Code
- **Prompt:** "I want to implement exercise 1" (the E1 steps from the week 4 guide: venv, `.env`, one `get_current_time` tool, a hand-written `while` loop on `stop_reason == "tool_use"`, `MAX_STEPS = 8`, print each turn).
- **Result:** `agent/tools.py` (tool definition + function), `agent/loop.py` (the loop), `main.py` (terminal), 4 tests with a fake client.
- **AI mistake:** the first version of the tests failed. The fake client saved a reference to the `messages` list, and the loop keeps appending to that same list, so the test read the final assistant reply instead of the `tool_result` it meant to check. Fix: the fake client saves a copy of the list on each call.
- **Something I learned:** on Windows `zoneinfo` has no timezone data, so `tzdata` must be installed or every timezone is "unknown".

### Tool description
- **Description used:** "Get the current date and time in one timezone. Use it whenever the user asks what time or date it is somewhere. Call it once per timezone."
- **Why:** "Call it once per timezone" tells the model to make one call per city, so "Tokyo and London" gives two calls.

## E2: Skill registry and web search

### 2026-10-30: the registry and web_search in mock mode
- **Tool:** Claude Code
- **Prompt:** "start E2 with mock mode" (the E2 steps from the week 4 guide: an `@skill` decorator, the `tools=[...]` list built from the registry, `web_search(query, count)` with only title, URL and snippet for the top 5, errors returned with `is_error`, and a mock mode for tests).
- **Result:** `agent/registry.py`, the time tool moved to `agent/skills/clock.py`, `agent/skills/search.py` with mock, Brave and SerpAPI modes and a cache for live results, and 16 new tests (20 in total) that never use the network.
- **AI mistake:** it wrote the search code with `httpx` assuming the Anthropic SDK had already installed it. It had not, so the tests could not import it; `httpx` is now in `requirements.txt`.
- **Something I learned:** `httpx.MockTransport` acts as a fake server, so a 429 or a timeout can be tested without a key or the internet.

### Tool description
- **Description used:** "Search the web and get the top results, each with a title, URL and short snippet. Use it for facts that may have changed recently or that you are not sure of, such as who holds a job now. Cite the URLs of the results you used in your answer."
- **Why:** "facts that may have changed recently" tells the model when to search instead of answering from memory, and "cite the URLs" makes it give sources.

### 2026-10-30: running on Groq
- **Tool:** Claude Code
- **Prompt:** "i dont have entropic key can use groq api key"
- **Result:** `agent/groq_client.py`, an adapter with the same `client.messages.create(...)` call as the Anthropic SDK, and `PROVIDER=groq` in `.env`. Only the choice of client in the loop changed; the steps of the loop did not.
- **Something I learned:** the two formats differ. Anthropic puts `tool_use` and `tool_result` blocks inside messages; OpenAI's format uses `tool_calls` and a separate `tool` message per result, with arguments as a JSON string and no `is_error` field.
- **AI mistake:** it set the default model to `llama-3.3-70b-versatile` from memory, and Groq answered 404 because it no longer offers it. Fix: list the real models with `GET /openai/v1/models` and use `openai/gpt-oss-20b`.
- **Bug found by running it:** the Windows terminal crashed printing a special hyphen (`‑`) in the answer, because it defaults to cp1252. `main.py` now sets the output to UTF-8. The tests could not catch this, because they never print to a real terminal.

### System prompt
- **Prompt used:** "When you use web_search, end your answer with a Sources list giving the full URL of each result you used. Write the URLs out in full, not as footnote marks."
- **Why:** with only the tool description, one run cited footnote marks like `【1†L1-L4】` instead of URLs. With this system prompt, 3 runs out of 3 gave full URLs.

## E3: Hooks

### 2026-10-30: logging and the guard
- **Tool:** Claude Code
- **Prompt:** "start E3" (the E3 steps from the week 4 guide: pre and post hook lists in the loop, a JSONL logging hook with UTC timestamps and duration, a guard pre-hook that can veto a call, and the same idea as a Claude Code hook).
- **Result:** `agent/hooks.py`, the hooks in `run_tool()` in the loop, a small `read_file` skill for .txt files (so the guard has something real to block; E5 extends it), `scripts/claude_log_bash.py`, and 16 new tests (42 in total).
- **Real run:** on Groq, `notes.txt` was read, and `../.env` was blocked and logged as `blocked`. The agent explained it could not read the file instead of crashing.
- **Design choice:** a guard that raises an error blocks the call, because a broken safety check must not let calls through. A logging hook that raises only prints a warning, because a full disk should not stop the agent.
- **Limit I know about:** the guard only checks arguments called `path`. A future file tool must use that name, or the guard will not see it.
