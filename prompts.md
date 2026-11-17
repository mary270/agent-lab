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

## E4: Memory

### 2026-10-30: three kinds of memory
- **Tool:** Claude Code
- **Prompt:** "start E4" (the E4 steps from the week 4 guide: in-context recall and what breaks when history is cut, `remember` and `recall` saved to JSON, `save_note` and `search_notes` on a local ChromaDB, and logging which memory was used).
- **Result:** `agent/skills/memory.py`, `history`, `max_history` and `use_tools` in the loop, `--chat`, `--max-history` and `--context-only` in `main.py`, and a `memory` field in the log. 59 tests in total.
- **Real runs on Groq:** with the full history it answered "Your name is Maryam". Cut to 4 messages, it said it did not have that information. After a restart it recalled the favourite dataset from the key-value store, and "Which optimiser does my advisor like?" found the note about "my supervisor" and "Adam" at distance 1.10.

### Problems found only by running it
- **Rate limit:** Groq's free tier allows 8,000 tokens a minute, and a 429 crashed the program. `GroqClient` now waits as long as Groq says and tries again, up to 3 times.
- **The forgetting test proved nothing:** the model saved my name with `remember`, then found it with `recall`, so cutting the history changed nothing. `--context-only` sends no tools, so the conversation is the only memory.
- **Wrong tool:** "What is my favourite dataset?" went to `search_notes`, not `recall`, and the agent said it did not know. The system prompt now says to try `recall`, then `search_notes`, then the keys `recall` lists.

- **Crash in `--context-only`:** I asked about new Anthropic tools with no tools available, the model still tried to call `web_search`, and Groq answered 400 `tool_use_failed`, which ended the chat. Now the system prompt says there are no tools, a bad tool call is tried again, and a failed question prints a message and the chat continues.

### Vector search can be wrong
Vector search always returns the closest note. "What is the capital of France?" returned a note about the lab meeting, at distance 1.85. I measured my notes and set `MAX_DISTANCE = 1.7`, because right answers scored 0.95 to 1.56.

### What each memory is good at
| Memory | Good at | Bad at |
|---|---|---|
| In-context | Everything said in this conversation, with no tool call | Costs tokens every turn; lost when cut or closed |
| Key-value | Exact facts, the same answer every time | Needs the right key |
| Vector | Finding a note from different words | Can return a wrong note; needs a distance cut-off |

## E5: File plugin

### 2026-10-30: reading PDFs
- **Tool:** Claude Code
- **Prompt:** "start E5" (the E5 steps from the week 4 guide: `read_file` for .txt and .pdf with page numbers, restricted to `./data` by the E3 guard, chunking and indexing into Chroma, and a comparison with Claude's document block).
- **Result:** `read_file` with `[page N]` markers and a `page` argument, a new `index_file` skill, sources shown in `search_notes`, a made-up 4-page report in `data/kestrel_report.pdf`, and 17 new tests (79 in total).
- **Real runs on Groq:** the agent found the 94.7 percent accuracy, which is only on page 3, and cited the page. After indexing, a question in other words found the learning rate through `search_notes`. `photo.png` gave the clear error.

### Problem found only by running it
- **The guard was not reached:** asked to read `../../etc/passwd`, the model refused by itself, so no tool call happened and nothing was logged. Even a forced tool call failed, because it would not write that path. So I sent that exact call through the real `run_tool()` hooks without the model, and it was blocked and logged. A harmless path, `../report.txt`, did go through the model to the guard.
- **What I learned:** the model's refusal is a nice extra, but it is not the safety control, because it cannot be relied on. The guard is, and it does not depend on what the model chooses.

### Not done: the Claude document block comparison
- The guide asks to compare sending a PDF straight to Claude with my extracted text. I have no Anthropic key, so I did not run it and have no results to report.

## E6: The research demo

### 2026-10-30: system prompt, questions and comparison
- **Tool:** Claude Code
- **Prompt:** "start E6" (the E6 steps from the week 4 guide: a ReAct-style system prompt with cited sources, 3 multi-hop questions, a LangChain or LlamaIndex rebuild of the search and file part, and 5 comparison bullets).
- **Result:** `demo.py`, a research system prompt, `compare/langchain_agent.py`, and saved mock results for the three questions. 85 tests in total.
- **Result of the demo:** 3 of 3 questions passed in 2 full runs, each with at least 2 different tools. Those runs used mock search, with results I wrote from known facts, so they test the agent's steps and not live web search. The final run needs a live search key.

### System prompt
- **Prompt used:** "You are a research agent. Work in steps: write a one-line plan, use a tool, read what it returned, then decide the next step. Answer only from what the tools returned, and say so if they did not give you the answer. Do not use your own knowledge of the facts." It is followed by the rules on sources, memory, PDFs and data.
- **Why:** with no tools, the model described a product called "Duet" as if it were real in 2 of 3 runs (E4). Answering only from tool results with sources is the fix for that.

### Problems found only by running it
- **Wrong model:** on question 3, `openai/gpt-oss-20b` read "mel spectrogram" on page 2, then decided the page named no audio representation, and looped until `MAX_STEPS` without an answer. A higher `MAX_STEPS` would only have hidden it. `openai/gpt-oss-120b` answered correctly, so it is the new default.
- **AI bug:** `recall('lab_start_year')` missed the key "lab start year". Keys now treat underscores and hyphens as spaces.
- **Checker too strict:** the model wrote "Gómez", and `demo.py` reported "Gomez" as missing. The check now ignores accents. The check only looks for words, so I still read the answers.
- **Security gap from the rebuild:** LangChain calls tools directly, so the guard did not run and the first version read `../requirements.txt`. `read_file` has no path check of its own, because I put that in a hook. A hook only protects calls that go through my loop.

### LangChain comparison
See the README. The main lesson: the framework saved code, but my guard and log did not come with it.

## Week 5a: MCP client

### 2026-11-13: my agent as a second client of the RunBoard MCP server
- **Tool:** Claude Code
- **Prompt:** "start the second client" (the week 5a guide asks for the MCP server to work from Claude Code and from one more client, Cursor or a custom one).
- **Result:** `agent/mcp_bridge.py`, `mcp_demo.py` and 15 tests. The bridge registers an MCP server's tools as skills, so `agent/loop.py` did not change and the E3 hooks log MCP calls too. 100 tests in total.
- **Decisions:**
  - The second client is my week 4 agent, not a new script, because the supervisor's worker will need the same bridge.
  - Tools are named `mcp__<server>__<tool>`, the convention Claude Code uses.
  - The model gets a `read_resource` tool, because a resource is chosen by the app and the model cannot ask for one on its own.
  - `confirm_writes` asks before any tool the server did not mark read-only. Claude Code does this for me; my own client has to do it itself.
  - One connection stays open for the whole conversation (anyio's blocking portal), instead of starting the server again for each call.
- **Result of the live run:** on Groq (`openai/gpt-oss-120b`), `python mcp_demo.py` answered "What are my top runs in RunBoard?" in 2 steps. It called `mcp__runboard__read_resource` with `runs://top` and listed my 7 top runs. The call is in `logs/tool_calls.jsonl` with status `ok`.
- **What I checked myself:** I asked the agent to record a run in "Digits baseline". It asked `Allow mcp__runboard__create_run ... [y/N]`, I typed `y`, and the run `mlp-64-from-my-agent` was saved in RunBoard. The log has the call with status `ok`. Its 22 seconds include the time I took to answer the question, because the timer starts before the pre hooks.

### 2026-11-13: one loop for several agents (prep for the supervisor)
- **Tool:** Claude Code
- **Prompt:** "Plan the supervisor", then "Start Phase A" (the first of five phases: the loop changes the workers need).
- **Result:** `run_agent` takes `tools=` (a list of skill names) and `system=`. `tool_definitions(names)` builds the limited list. The Groq adapter passes token counts on as `response.usage`. 11 new tests, 111 in total.
- **Decisions:**
  - No second loop. A worker is the same loop with its own tool list and instructions.
  - The tool list is checked when a tool runs, not only when the tools are sent. A model can write the name of a tool it was never sent, so the check has to be in my code.
  - A skill name that is not registered raises an error, so a typo in a worker's tool list is found at once and not as a silently missing tool.
  - The defaults did not change, so the week 4 demos behave as before.
- **What I checked myself:** I ran `python main.py "What time is it in Tokyo?"` on Groq after the change. The agent called `get_current_time` and answered in 2 steps, the same as in week 4, so the new options did not change the default behaviour.

### 2026-11-13 and 2026-11-16: supervisor and two workers
- **Tool:** Claude Code
- **Prompt:** "Start Phase B" (the week 5a guide's E4: a supervisor that routes to at least two workers, with Pydantic models as the contract between them, and one retry on a validation failure).
- **Result:** `agent/contracts.py` (`RouteDecision`, `WorkerResult`, `ask_structured`), `agent/supervisor.py` (the supervisor and the `runboard` and `research` workers), `supervisor_demo.py`, and 18 tests. 129 tests in total.
- **Decisions:**
  - Structured output comes from a forced tool call whose input schema is the Pydantic model. My loop and Groq adapter already supported forcing a tool, so it works on both providers.
  - The worker sees only the supervisor's instructions, never the user's message, so a vague `RouteDecision` shows up at once as a worker that cannot do its task.
  - Only the `runboard` worker gets the "ask before writing" hook, because it is the only one that can write.
  - A worker that hits `MAX_STEPS` is marked `failed` in code. That is a fact, so no model call is spent judging it.
  - If the report never validates, the worker's answer is kept and the status is `needs_user`. The work may have succeeded, so it is not thrown away.
- **AI mistake found by running it:** in the first live run, the worker's report said "Listed the top runs from RunBoard" and left out the runs. I had described `summary` as "the answer or outcome, in a few sentences", and the model summarised what it did instead of giving the answer. The field description and the report prompt now say that the summary must carry the answer itself. All the tests passed before the fix, because a fake model returns whatever the test gives it. Only a real model showed the problem.
- **Result of the live runs, on Groq (`openai/gpt-oss-120b`):**
  - "What are my top runs in RunBoard?" was routed to `runboard`. Status `done`, with my 7 top runs in the summary.
  - "Who introduced the Adam optimizer, and in which paper?" was routed to `research`. Status `done`: Kingma and Ba, "Adam: A Method for Stochastic Optimization", ICLR 2015. Two of its three searches timed out and the worker recovered with another query. It also made one pointless `read_file` call with an empty path. `artifacts` came back empty, although the source URL was in the search result.
- **What I checked myself:** I asked the supervisor to record a run in "Digits baseline". It routed the request to `runboard`, the worker asked `[y/N]` before writing, I typed `y`, and the run `mlp-64-from-supervisor` was saved. The tool log has `mcp__runboard__create_run` with status `ok` and every value I gave, so the supervisor's instructions carried all of them to the worker.

### 2026-11-16: routing eval, the supervisor against a single agent
- **Tool:** Claude Code
- **Prompt:** "start c" (the week 5a guide's E4: a 5-case eval set, 2 per worker and 1 ambiguous, the routing accuracy, and one paragraph on whether a single agent with all the tools would have done as well, with evidence).
- **Result:** `routing_eval.py`, 12 tests, and `eval/routing_results.json`. 141 tests in total.
- **Decisions:**
  - Only the decision is scored. The supervisor's `RouteDecision` is compared with the expected worker, and for the single agent the first tool it asks for is mapped to its worker. No tool is run, so the eval cannot write to RunBoard.
  - The single agent gets exactly the tools the two workers have, so the comparison is fair.
  - Each case is asked 3 times, because the model does not always answer the same way.
  - The tricky case mentions RunBoard but is a research question, to see whether a keyword pulls either system to the wrong worker.
  - Tokens are counted per system with a small wrapper around the client, because accuracy without cost is half a comparison.
- **Result of the live run, on Groq (`openai/gpt-oss-120b`):** supervisor 15/15, single agent 15/15. The supervisor's routing call used 473 input tokens on average and the single agent's first call 1,009. The whole eval took 2 minutes 17 seconds for 30 model calls.
- **What it means:** the supervisor did not route better than one agent with every tool. It adds two model calls per request (route and report). What it does give is control: the research worker cannot write to RunBoard, and the hand-offs are validated. I wrote this in the README as it is, and I will not present the supervisor as an accuracy improvement.
- **Limits:** five cases, two workers, five tools and one model. This is an easy routing problem and a small sample.
- **What I checked myself:** I ran `python routing_eval.py` myself, each case once. Supervisor 5/5 and single agent 5/5, with the same token averages as the 3-repeat run (473 and 1,009 input tokens per call). So the tie held on a second, separate run.

### 2026-11-16: tracing across the supervisor, the workers and the tools
- **Tool:** Claude Code
- **Prompt:** "Start Phase D" (the week 5a guide's E5: a trace id per request and a span id per agent step and tool call, one decorator at the tool-execution point, tokens, redaction, and JSONL written locally).
- **Result:** `agent/tracing.py`, `trace_view.py` and 20 tests. `run_tool` has the `@trace_tool_call` decorator, `run_supervisor` and `run_worker` open agent spans, and the week 4 log hook adds `trace_id` and `agent`. 163 tests in total.
- **Decisions:**
  - Three kinds of span: agent, llm and tool. The parent link makes the tree supervisor, then worker, then tool.
  - Tools are traced in one place. Every tool of every agent already went through `run_tool`, so one decorator covers them all, MCP tools included.
  - Model calls are traced by wrapping the client, so the supervisor, the workers and `ask_structured` did not each need tracing code.
  - A failed tool sets the span to `error` from the result, because tools return errors and do not raise.
  - Tracing is off unless a trace is started, so the week 4 demos did not change.
  - Local JSONL with OpenTelemetry GenAI attribute names. Sending spans to Langfuse is not built: it needs an account and a key, and the local trace already meets the guide's "done when" list.
- **Not checked:** I used the OpenTelemetry GenAI attribute names as I know them (`gen_ai.agent.name`, `gen_ai.tool.name`, `gen_ai.usage.input_tokens` and so on). I did not check them against the current version of the specification, which the guide says has moved.
- **Also fixed:** `routing_eval.py` replaced `eval/routing_results.json` on every run, which overwrote the results the README quotes. A run now goes to its own dated file in `eval/runs/`, and only `--save` replaces the committed file.
- **Result of the live run, on Groq:** "What are my top runs in RunBoard?" gave one tree: request, supervisor, its routing call, the `runboard` worker, three model calls and one `read_resource` tool call. Supervisor 664 tokens, worker 3,823 tokens. The routing was about 15% of the request's tokens, and the worker's report call cost more than the routing.
- **What I checked myself:** I ran `python supervisor_demo.py "What are my top runs in RunBoard?"` and then `python trace_view.py`. Both printed the same tree for trace `6a8cc06b`: request, supervisor, its routing call, the `runboard` worker, three model calls and one `read_resource` tool call. I added up the worker's three `chat` lines by hand (804 + 1,422 + 844 input, 70 + 368 + 451 output) and they match the totals the trace prints (3,070 and 889).

### 2026-11-16: replay, a tool broken on purpose, and the cost table
- **Tool:** Claude Code
- **Prompt:** "Start Phase E" (the rest of the week 5a guide's E5: `replay.py` that re-runs a saved transcript up to step N with a stubbed tool result, break one tool on purpose and find it from the trace, and a cost table of tokens per agent for the 5 eval runs).
- **Result:** `agent/transcripts.py`, `replay.py`, `broken_tool_demo.py`, `cost_table.py`, `eval/cost_table.json` and 20 tests. 183 tests in total.
- **Decisions:**
  - A transcript is saved after every step of a traced agent, so a run that crashes still leaves one.
  - The transcript holds the full tool definitions, so a replay needs neither the registry nor a running MCP server.
  - A replay makes one model call and runs no tool, so it can never write.
  - Secrets are removed from transcripts, but long text is kept whole. A tool result cut to 200 characters could not be replayed faithfully.
  - The cost table answers "no" to every write, so it never saves a run in RunBoard.
- **Bug found by running it:** `sys.exit()` inside the MCP connection's `with` block came out as a long ExceptionGroup traceback, because the connection's background thread wrapped the exit. `supervisor_demo.py` had the same mistake since the supervisor PR. Both scripts now leave the block first and exit after it.
- **Result of the broken tool, live on Groq:** the request crashed with a Groq 400 error that does not mention the clock. The trace showed the real cause: `get_current_time` failed first, in 1 ms, with `{'timezone': 'Asia/Tokyo'}`, the argument its own definition asked for, and "unexpected keyword argument 'timezone'". The model then tried malformed tool calls and Groq rejected them for 12 seconds. The replay with a good time answered "21:30 JST", so the tool was the cause. The model also handled the failure badly: instead of reporting that the tool failed, it sent malformed tool calls until Groq rejected them.
- **Result of the cost table, live on Groq:** 40,955 tokens for 5 requests in 4 minutes. The supervisor used 3,439 of them (8%). Only 2 of 5 requests finished as `done`.
- **What the cost table also found:** two research requests hit `MAX_STEPS`. The traces show 7 web searches each, almost all successful. The research worker kept searching and never answered, and those two requests cost 13,307 and 16,766 tokens, against 2,777 for the one that finished. It is fixed in the next entry.
- **Cost of the measurement itself:** the two long requests made about 14 live SerpAPI searches, out of the free 250 a month.
- **What I checked myself:** I ran `python broken_tool_demo.py` myself on 17 November. The trace marked `execute_tool get_current_time` as ERROR, with the argument `timezone` and "unexpected keyword argument 'timezone'". Below it was a `chat` span of 9.9 seconds with 0 tokens, also ERROR. The replay with a good time answered 21:30. The Groq error at the top of my output was worded differently from the one in my first run (a property was missing, against malformed JSON), but both came after the tool had already failed.

### 2026-11-17: a search budget for the research worker
- **Tool:** Claude Code
- **Prompt:** "Fix it first" (the research worker searching until `MAX_STEPS` on two of the five requests in the cost table).
- **Result:** `SEARCH_BUDGET = 4`, a `call_budget` pre hook in `agent/hooks.py`, a `tool_budgets` field on `Worker`, a new research prompt, `--only` for `cost_table.py`, and 9 tests. 192 tests in total.
- **Decisions:**
  - Two parts, as with the tool list. The instruction tells the model the number and what to do when it is used up. The hook refuses the call after the budget, with a message that says to answer from what it has. The hook is the control, because a model can ignore an instruction.
  - Four, not three. A search that times out still counts, and a live run had two timeouts in a row. Three would have left nothing to answer from.
  - The hook is built fresh for each task, so the second task does not start with the first one's calls used. A test checks this.
  - The research prompt no longer says "say so if they did not give you the answer" on its own. That sentence pushed the worker to keep searching until it found a perfect answer. It now says to give what the results did show and name the gaps.
  - The budget is only on the research worker. The RunBoard worker has one write tool and no loop problem.
- **Result, live on Groq, 17 November:** 6 of 6 runs of `research-web` and `tricky` finished with an answer, where the 16 November table had 0 of 2 (the two re-runs are in `eval/runs/`, which is not committed). The full table: 39,772 tokens against 40,955 before. Tokens barely moved because each search returns 5 results that every later call sends again. Fewer results per search is the lever for cost, and it is not done.
- **What I found by reading the answers, not the status:** in one run, 3 of 4 searches timed out and the worker wrote that the Adam paper was "presented at ICLR in 2014". Its one successful result did not say that, and the paper was at ICLR 2015. The worker did not say what it could not confirm, although the new prompt asks for it. So `done` means the worker finished, not that the answer is supported. I wrote this in the README and did not try to fix it here. I also did not check the claims in the `tricky` answer against its search results.
