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
