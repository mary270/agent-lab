# Agent Lab

A research agent built by hand in Python with the Anthropic SDK, one feature at a time (week 4 of the Arbisoft internship, web track). No agent framework: the loop, the tools, the hooks and the memory are all written here, so each part can be explained.

**Recorded runs:** https://agent-lab-traces.netlify.app shows my saved traces as trees (supervisor, workers, model calls and tools, with tokens and time). It is a static page in `site/`; `python scripts/export_site.py` remakes `site/traces.json` from `logs/traces.jsonl`.

## Progress
| Exercise | What it adds | Status |
|---|---|---|
| E1 | The raw tool loop with one tool (`get_current_time`) and `MAX_STEPS` | Done |
| E2 | Skill registry and web search (mock, Brave or SerpAPI) | Done |
| E3 | Hooks: tool-call logging and a guard | Done |
| E4 | Memory: in-context, key-value, vector (ChromaDB) | Done |
| E5 | File-read plugin for .txt and .pdf | Done, except the Claude document block comparison |
| E6 | Multi-step research demo and a LangChain comparison | Built; live search run and demo video to do |
| Week 5a | MCP client: the agent uses the tools of my RunBoard MCP server | Done |
| Week 5a | Supervisor routing to two workers, with validated hand-offs | Done |
| Week 5a | Routing eval: the supervisor against a single agent | Done |
| Week 5a | Tracing: one tree per request, with tokens per agent | Done |
| Week 5a | Replay, a tool broken on purpose, and the cost table | Done; the research worker has a search budget, answers are not checked against their sources |

## How the loop works (E1)
1. The question and the tool definitions are sent to Claude.
2. If Claude's answer has `stop_reason == "tool_use"`, it is asking for a tool. Claude never runs code: `agent/loop.py` runs the Python function and sends the result back as a `tool_result` block, linked to the request by `tool_use_id`.
3. This repeats until Claude answers with text. `MAX_STEPS = 8` stops the loop if it never does.
4. Tool errors (an unknown timezone, an unknown tool) are sent back with `is_error: true`, so the model can fix its call instead of the program crashing.

## How skills work (E2)
1. Each tool is a Python function with the `@skill` decorator (`agent/registry.py`), which stores its name, description, JSON schema and the function itself.
2. The loop builds the `tools=[...]` list it sends to Claude from the registry, and runs a tool by its name through `run_skill()`. A new tool is one decorated function: the loop does not change.
3. `web_search(query, count)` returns only the title, URL and snippet of the top 5 results. `SEARCH_MODE` in `.env` picks where they come from:
   - `mock` (the default): saved results from `agent/skills/mock_search.json`. No key, no network, no quota.
   - `brave` or `serpapi`: the real API, with its key in `.env`. Results are cached in `.search_cache/`, so the same question twice costs one search.
4. No key, a timeout, a 429 or any other failure comes back as an error `tool_result` (`is_error: true`), so the model can try again or answer without search. The loop never crashes.

## How hooks work (E3)
Every tool call goes `pre hooks -> skill -> post hooks` (`agent/hooks.py`). The skills know nothing about this, so a new skill is logged and guarded without any extra code.
- `guard_data_folder` (pre): refuses any `path` argument outside `./data`, such as `../.env`. The skill never runs, and the model gets the refusal as an error `tool_result`, so it can recover.
- `log_tool_call` (post): adds one JSON line per call to `logs/tool_calls.jsonl`: the UTC time, tool, arguments, `duration_ms` and `ok`, `error` or `blocked`.
- If a guard itself breaks, the call is blocked. If a post hook breaks, the agent prints a warning and carries on.

`scripts/claude_log_bash.py` is the same idea for Claude Code: a `PostToolUse` hook that logs each Bash command to `logs/claude_bash.jsonl`. The difference is where they run: my Python hooks run inside my own loop, for my agent's tools. A Claude Code hook is run by Claude Code on the machine, for Claude Code's tools, and it is set up in `.claude/settings.json`.

## How memory works (E4)
| Memory | Where it lives | Survives a restart | Good at | Bad at |
|---|---|---|---|---|
| In-context | The `history` list sent on every turn | No | Everything in the conversation, with no tool call | Costs tokens on every turn; lost when cut or closed |
| Key-value (`remember`, `recall`) | `memory/facts.json` | Yes | Exact facts, always the same answer | Needs the right key; no search by meaning |
| Vector (`save_note`, `search_notes`) | `chroma/`, local ChromaDB | Yes | Finding a note from different words | Can return a wrong note; only a closest match, not a fact |

- Vector search always returns the closest note, even for an unrelated question. So `MAX_DISTANCE = 1.7` cuts off bad matches, and each result shows its distance. I measured that value: questions in other words scored 0.95 to 1.56, and an unrelated question scored 1.85. It would need checking again with more notes.
- The log has a `memory` field for key-value and vector calls. In-context memory has no tool call, so nothing is logged for it.

## How the file plugin works (E5)
- `read_file(path, max_chars, page)` reads `.txt` and `.pdf` files. PDF text comes back with `[page N]` markers, so the model can cite the page. Long files are cut and say so, and `page` reads one page.
- `index_file(path)` splits a file into overlapping chunks of 1,000 characters and saves them in the Chroma notes with their file and page, so `search_notes` can find a passage by meaning. Indexing a file again replaces its chunks.
- Both only read inside `./data`: the E3 guard checks every `path` argument, and refused calls are logged as `blocked`.
- Missing, broken or scanned files and unsupported types come back as clear error tool results.
- Text from files and web results is data, not instructions. The system prompt says so, because a PDF can contain text written to trick the model. The guard is the real control: it still holds if the model is tricked.

## The research demo (E6)
`demo.py` saves three remembered facts, then asks three questions. Each needs a file, a web search and a remembered fact. For each one it prints the answer, the tools used, and any expected words missing from the answer.

```bash
python demo.py
```
It runs with only free tiers: a Groq key for the model, plus a Brave or SerpAPI key for live search. Without a search key, `SEARCH_MODE=mock` uses saved results that cover these questions. The first line it prints says which mode ran.

## LangChain comparison (E6)
`compare/langchain_agent.py` rebuilds the search and file part with LangChain's `create_agent`:
```bash
pip install -r compare/requirements.txt
python -m compare.langchain_agent "In kestrel_report.pdf, which optimizer did the best run use?"
```
- **Less code:** about 60 lines, because LangChain writes the loop. Mine is about 140 lines, but I can explain each one.
- **Hooks do not carry over:** LangChain calls the tools directly, so my guard and log did not run. The first version read `../requirements.txt`, outside `./data`. I had to call the guard by hand, and those calls are still not logged.
- **Debugging:** in my loop, each turn prints its messages and tool results, and the bad `recall` key was easy to see. With LangChain the steps happen inside `invoke()`, so I only read them from the result afterwards.
- **Control:** retries, the system prompt and the tool list are one-line options in LangChain. In my loop I had to write them, but a change like `--context-only` was also simple to add.
- **Same answer:** on the one question I tried, both used the same tools and gave the same answer, because the model and skill functions are the same. The framework changes who runs the loop, not how good the agent is. One question is not a benchmark.

## MCP client (week 5a)
In week 4 every tool was a Python function in this repo. An MCP server is a separate program that offers tools over a protocol, so any client can use them. `agent/mcp_bridge.py` makes this agent such a client: it connects to a server and registers each of its tools as a skill, so the loop, the hooks and the log treat them like any week 4 tool. `agent/loop.py` did not change.

The server is my own [runboard-mcp](https://github.com/mary270/runboard-mcp). Claude Code was its first client and this agent is the second, with no change to the server.
```bash
python mcp_demo.py
python mcp_demo.py "Record a run in Digits baseline: MLP 64, adam, learning rate 0.005, batch size 32, 20 epochs, accuracy 97.5, named mlp-64-from-my-agent."
```
It needs RunBoard running, a RunBoard API key in `runboard-mcp/.env`, and the `runboard-mcp` folder next to this one (or `RUNBOARD_MCP_DIR` set).

A host such as Claude Code does three things that my client had to do itself:
- **Names:** a tool is registered as `mcp__<server>__<tool>`, for example `mcp__runboard__create_run`, so two servers can both have a tool called `search`.
- **Resources:** a resource is data the app chooses to read, and the model cannot ask for one on its own. The bridge gives the model one extra tool, `mcp__runboard__read_resource`, whose description lists the resources.
- **Permission:** Claude Code asks before a tool runs. Here `confirm_writes` is a pre hook that asks `[y/N]` before any tool the server did not mark read-only. A "no" goes back to the model as a blocked call, and the log records it as `blocked`.

The MCP SDK is async and my loop is not, so the bridge runs the client on a background thread (anyio's blocking portal) and keeps one connection open for the whole conversation.

## One loop, several agents (week 5a)
A supervisor needs workers with different jobs. Instead of a second loop, `run_agent` takes two options:
```python
run_agent(question, tools=['web_search', 'read_file'], system='You are the research worker...')
```
- **`tools`** is a list of skill names. The agent is sent only those tools. It is also refused any other tool, because a model can still write the name of a tool it was not sent. Not sending a tool is a hint; refusing to run it is the control.
- **`system`** replaces the research agent's instructions.

Left out, the agent has every skill and the research prompt, so `main.py`, `demo.py` and `mcp_demo.py` work as before. The Groq adapter now also passes the token counts on (`response.usage`), under Anthropic's names, for the tracing layer.

## Supervisor and two workers (week 5a)
```
user request -> supervisor --RouteDecision--> worker --WorkerResult--> user
```
```bash
python supervisor_demo.py "What are my top runs in RunBoard?"
python supervisor_demo.py "Who introduced the Adam optimizer, and in which paper?"
```
- **The supervisor** (`agent/supervisor.py`) makes one model call and has no tools. It chooses a worker and writes the task for it.
- **The workers** are the week 4 loop with their own tool list and instructions:

| Worker | Tools | Can write? |
|---|---|---|
| `runboard` | The RunBoard MCP tools: `create_run`, `read_resource` | Yes, after the `[y/N]` question |
| `research` | `web_search`, `read_file`, `get_current_time` | No |

- **The hand-offs are Pydantic models** (`agent/contracts.py`), so one agent never has to guess what another meant:

| Model | Fields | Written by |
|---|---|---|
| `RouteDecision` | `worker`, `instructions`, `success_criteria` | The supervisor |
| `WorkerResult` | `status` (`done`, `failed`, `needs_user`), `summary`, `artifacts` | The worker |

**How the model is made to answer in that shape.** `ask_structured` forces it to call a tool whose input schema is the Pydantic model, then validates the call. An invalid one goes back to the model with the reason, once. After two invalid tries it raises, so bad data is never passed on.

**The worker sees only the supervisor's instructions**, not the user's message. That is why `RouteDecision.instructions` must be complete on its own.

**What the worker reports.** After its loop ends, the worker makes one more call to write its `WorkerResult`, from its final answer and a list of what its tools did, not from the whole transcript. A worker that hits `MAX_STEPS` is marked `failed` in code, with no extra model call.

**The cost.** A supervised request makes two more model calls than the single agent: one to route and one to report. Whether the routing is worth that is measured in the routing eval, not assumed.

## Is the supervisor worth it? (week 5a routing eval)
```bash
python routing_eval.py --repeats 3          # saved to its own dated file in eval/runs/
python routing_eval.py --repeats 3 --save   # replaces eval/routing_results.json
```
Five requests, each with the worker that should handle it: two for RunBoard, two for research, and one tricky one that mentions RunBoard but is really a research question. Two systems answer "who should do this?":
- **Supervisor:** one model call that returns a `RouteDecision`. Correct if it names the expected worker.
- **Single agent:** one model call with every tool from both workers. Correct if the first tool it asks for belongs to the expected worker.

Only the decision is scored and no tool is run, so the eval writes nothing to RunBoard. Results on Groq (`openai/gpt-oss-120b`), 16 November 2026, each case asked 3 times (saved in `eval/routing_results.json`):

| Case | Expected | Supervisor | Single agent |
|---|---|---|---|
| runboard-read | runboard | 3/3 | 3/3 |
| runboard-write | runboard | 3/3 | 3/3 |
| research-web | research | 3/3 | 3/3 |
| research-file | research | 3/3 | 3/3 |
| tricky | research | 3/3 | 3/3 |
| **Total** | | **15/15** | **15/15** |

| | Input tokens per call | Output tokens per call |
|---|---|---|
| Supervisor's routing call | 473 | 215 |
| Single agent's first call | 1,009 | 106 |

**Would a single agent with all the tools have done as well? Yes, on this eval.** Both routed 15 of 15 correctly, including the tricky case, so the supervisor did not improve routing at all. It also costs more. The single agent's first call is already its first step of real work, while the supervisor's routing call only decides who works, and the worker then reports with one more call. That is two extra model calls on every request. The supervisor's routing call is smaller (473 input tokens against 1,009, because it carries one tool schema and not five), but that does not make up for two extra calls.

What the supervisor does give is not accuracy but **control**: the research worker cannot write to RunBoard at all, because the tool is not in its list and the loop refuses it, and every hand-off is a validated Pydantic model. With one agent, the only thing stopping a wrong write is the `[y/N]` question.

**Limits of this result.** Five cases, two workers, five tools and one model make an easy routing problem. It shows that a supervisor is not needed for routing at this size. It does not show what happens with ten workers or fifty tools, where a single agent's tool list gets long. So for a system this small I would use a single agent, and add a supervisor only when workers need different permissions.

## Tracing (week 5a)
The week 4 log is a flat list of tool calls. With a supervisor and workers it cannot say which agent made a call, which request it belonged to, or what the model calls cost. A trace can. `agent/tracing.py` gives every request a `trace_id` and every piece of work a span with a `span_id` and a `parent_id`:
```
request  (5804 ms)
  invoke_agent supervisor  (5505 ms)
    chat  (956 ms, 461 in + 203 out tokens)
    invoke_agent runboard  (4545 ms)
      chat  (605 ms, 824 in + 81 out tokens)
      execute_tool mcp__runboard__read_resource  (733 ms, result 1650 chars)
      chat  (1222 ms, 1442 in + 369 out tokens)
      chat  (1976 ms, 823 in + 284 out tokens)

supervisor  1 model calls, 461 in + 203 out tokens
runboard    3 model calls, 3089 in + 734 out tokens
```
That is a real trace of "What are my top runs in RunBoard?" on Groq, 16 November 2026. `supervisor_demo.py` prints the tree after each request, and `trace_view.py` shows a saved one again:
```bash
python trace_view.py            # the most recent trace
python trace_view.py --list     # every saved trace
python trace_view.py 1dbd778f   # one trace, by the start of its id
```
- **Three kinds of span:** `agent` (one agent's whole turn), `llm` (one model call, with its tokens) and `tool` (one tool call, with its arguments, duration, result size and error).
- **Three places, not thirty.** Model calls are traced by wrapping the client (`TracedClient`). Tool calls are traced by one decorator, `@trace_tool_call`, on `run_tool`, the single place every tool of every agent is run, MCP tools included. Agents open a span around their own work.
- **The agent's name is passed down,** so each model and tool call knows which agent it belongs to.
- **A failed tool is an error span.** A tool that fails returns an error result and does not raise, so the status is read from the result. Without that, every tool span would say `ok`.
- **Secrets are redacted.** Arguments whose name looks like a secret (`api_key`, `password`, `Authorization`) and values that look like an API key are replaced with `[redacted]`, and long values are cut.
- **Stored locally.** Each finished span is one JSON line in `logs/traces.jsonl`, so a run can be read later with no service running. The attribute names follow OpenTelemetry's GenAI conventions (`gen_ai.agent.name`, `gen_ai.tool.name`, `gen_ai.usage.input_tokens`), so the spans could later be sent to Langfuse or another tracing tool. That export is not built.
- **Off by default.** Outside a traced request nothing is recorded, so the week 4 demos are unchanged. Inside one, the week 4 tool log also gains `trace_id` and `agent`.

What the trace above shows that the old log could not: the supervisor's routing is cheap (664 tokens of 4,487, about 15%), and the worker's report call (823 in, 284 out) costs more than the routing.

## Replay: was it the model or the tool? (week 5a)
A trace shows where a run went wrong, but not who is to blame. During a traced request each agent's conversation is saved to `logs/transcripts/`, with its instructions and full tool definitions. `replay.py` takes that conversation up to step N, puts a tool result of my choosing in place of the real one, and asks the model for its next move:
```bash
python replay.py --list
python replay.py 6a8cc06b35d0-runboard                    # show its steps
python replay.py 6a8cc06b35d0-runboard --step 1           # ask again with the recorded result
python replay.py 6a8cc06b35d0-runboard --step 1 --result "Friday 13:00 (JST)"
```
- The model does the right thing with a good result: the tool was at fault.
- The model still goes wrong with a good result: the model, or its prompt, is.

A replay makes one model call and runs no tool, so it can never write anything.

### Breaking a tool on purpose
```bash
python broken_tool_demo.py
```
The script changes `get_current_time` so its function expects `tz`, while its definition still tells the model `timezone`. Then it asks "What time is it in Tokyo right now?". Live on Groq, 16 November 2026:
```
The request crashed: Groq answered 400: ... "code":"tool_use_failed" ...

request  (15126 ms)
  invoke_agent supervisor  (14785 ms, ERROR)
    chat  (1686 ms, 461 in + 177 out tokens)
    invoke_agent research  (13094 ms, ERROR)
      chat  (583 ms, 516 in + 53 out tokens)
      execute_tool get_current_time  (1 ms, result 92 chars, ERROR)
      chat  (12501 ms, 0 in + 0 out tokens, ERROR)

   tool:      get_current_time
   agent:     research
   arguments: {'timezone': 'Asia/Tokyo'}
   error:     Bad arguments for get_current_time: function() got an unexpected keyword argument 'timezone'
```
The error the user sees is from Groq and says nothing about the clock. The trace shows the real order: the tool failed first, in 1 ms, with the argument its own definition asked for. After that the model tried to work around the error with malformed tool calls, and Groq rejected them for 12 seconds until the request crashed. The replay, with a good time in place of the error, answered "21:30 JST". So the tool was the cause. The model did not handle the failure well either: instead of telling the user the tool had failed, it sent malformed tool calls until Groq rejected them. That is a second, separate problem.

### What the supervisor costs
```bash
python cost_table.py                              # saved to its own dated file in eval/runs/
python cost_table.py --save                       # replaces eval/cost_table.json
python cost_table.py --only research-web tricky   # run only some of the five
```
The five routing-eval requests, run all the way through and added up per agent from their traces. Groq, 17 November 2026 (`eval/cost_table.json`):

| Case | Worker | Status | Supervisor tokens | Worker tokens | Total | Model calls | Tool calls |
|---|---|---|---|---|---|---|---|
| runboard-read | runboard | done | 570 | 4,406 | 4,976 | 4 | 1 |
| runboard-write | runboard | failed | 673 | 2,805 | 3,478 | 4 | 1 |
| research-web | research | done | 753 | 10,871 | 11,624 | 9 | 6 |
| research-file | research | done | 736 | 2,335 | 3,071 | 4 | 1 |
| tricky | research | done | 784 | 15,839 | 16,623 | 10 | 7 |
| **Total** | | | **3,516** | **36,256** | **39,772** | **31** | |

- **runboard-write is `failed` on purpose.** The script answers "no" to every write, so nothing is saved in RunBoard. A real save would cost a little more.
- **The supervisor is the cheap part:** 9% of all tokens, about 700 per request.

**A problem the first version of this table found, and the fix.** On 16 November, `research-web` and `tricky` both hit `MAX_STEPS` (13,307 and 16,766 tokens). The traces showed the research worker making 7 web searches each, almost all successful, and never stopping to answer. The worker now has a budget of `SEARCH_BUDGET = 4` searches per task, in two parts:
- **The instruction** tells the worker the number and what to do when it is used up: answer, and say what could not be confirmed.
- **A pre hook, `call_budget`,** refuses the fifth search with a message that tells the model to answer from what it has. The hook is the control and the instruction is the hint, the same lesson as the tool list. The hook is built fresh for every task, so one task cannot use up the next one's budget.

**What the fix did and did not do.** Across the full table and two re-runs of the two failing requests, 6 of 6 research requests that had hit `MAX_STEPS` now finished with an answer. The hook refused a fifth search in 3 of those 6. But the tokens barely moved: the full table cost 39,772 tokens against 40,955 before, and `tricky` is still 16,623. Each search returns 5 results of about 1,600 characters, and every later model call sends them all again. Fewer results per search is the lever for cost, and it is not done.

**What `done` does not mean.** It means the worker finished and reported, not that the answer is right. In one re-run, 3 of the 4 searches timed out, leaving one result. That result showed "Kingma & Ba (2014)" and "Kingma and Ba - 2015". The worker wrote that the paper was "presented at ICLR in 2014". The result did not say that, and the paper was at ICLR 2015. The instruction to say what it could not confirm was not followed. A budget can leave a worker with too little to go on, and nothing here checks that an answer is supported by its sources. That is separate work.

## Choosing the model provider
`PROVIDER` in `.env` picks the model: `anthropic` (needs `ANTHROPIC_API_KEY`) or `groq` (needs `GROQ_API_KEY`, free tier). `agent/groq_client.py` has the same `client.messages.create(...)` call as the Anthropic SDK and translates to and from OpenAI's message format, so the loop works the same with both. The free tier allows 8,000 tokens a minute, so on a 429 it waits and tries again.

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
python main.py "Who is the current CEO of Anthropic and when was the company founded?"
python main.py "What optimizer do my notes in notes.txt mention?"
python main.py "Use read_file with the path ../.env and tell me what it says."
python main.py --chat
python main.py --chat --context-only --max-history 4
python main.py "According to kestrel_report.pdf, what test accuracy did the best run reach, and on which page?"
```
The second one forces a tool call on every turn, so the loop only ends at `MAX_STEPS`. The last one is refused by the guard. Every call is in `logs/tool_calls.jsonl`. `--chat` keeps one conversation going; `--context-only` gives the model no tools, and with `--max-history 4` it forgets what was said earlier. Each turn prints who spoke and the content block types, for example `assistant: text, tool_use, tool_use`.

## Tests
```bash
python -m pytest
```
The tests use a fake client instead of Claude, and mock search or a fake search server (`httpx.MockTransport`), so they need no API key and no network.

## Files
```
agent/registry.py        the @skill decorator and the list of every skill
agent/skills/clock.py    get_current_time
agent/skills/search.py   web_search (mock, Brave, SerpAPI)
agent/skills/files.py    read_file and index_file (.txt and .pdf, inside ./data)
agent/skills/memory.py   remember, recall, save_note, search_notes
agent/hooks.py           the pre and post hooks: the guard and the log
demo.py                  the three multi-step questions
compare/                 the LangChain version
agent/mcp_bridge.py      the MCP client: a server's tools become skills
mcp_demo.py              the agent using my RunBoard MCP server
agent/contracts.py       RouteDecision, WorkerResult and ask_structured
agent/supervisor.py      the supervisor and the two workers
supervisor_demo.py       route one request and print the result
routing_eval.py          the 5-case routing eval: supervisor against a single agent
eval/routing_results.json   the eval results the README quotes (replaced only by --save)
agent/tracing.py         traces: spans, redaction, the tree and tokens per agent
trace_view.py            show a saved trace
agent/transcripts.py     save and load each agent's conversation
replay.py                replay a transcript up to one step with a chosen tool result
broken_tool_demo.py      break a tool on purpose and find it from the trace and a replay
cost_table.py            tokens per agent for the five eval requests
eval/cost_table.json     the cost table the README quotes (replaced only by --save)
agent/skills/mock_search.json   the saved results for mock mode
agent/groq_client.py     the adapter that lets the loop run on Groq
agent/loop.py            the agent loop
main.py                  ask a question from the terminal
tests/                   tests with a fake client
data/                    the only folder the agent can read
scripts/                 the Claude Code hook
prompts.md               every significant prompt, the result, and the AI's mistakes
```

## Secrets
The API keys (Anthropic or Groq, and Brave or SerpAPI) live only in `.env`, which is in `.gitignore`. `.env.example` shows the names with no values.
