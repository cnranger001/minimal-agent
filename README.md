# Minimal agent

A small, extensible Python agent. At its core it is a loop:

**model → tool call or final answer → observe → repeat**

until the model stops, or a turn cap is hit.

## Follow one run

Start with `test_deepseek_local_tool_results_share_one_user_message` in
[`tests/test_agent.py`](tests/test_agent.py). It runs the CLI with two simulated
HTTP responses so you can step through the whole example offline.

1. [`main()`](agent/__main__.py) creates the client and tools. `chat()` reads your question at `You>`.
2. [`run()`](agent/loop.py) sends the prompt and goal to the model.
3. [`complete()`](agent/deepseek.py) assembles two local tool calls from the stream.
4. [`ToolRegistry.call()`](agent/tools.py) runs `calc` and `memory_read`.
   The client sends both results to the model together.
5. The second reply contains just text, so `run()` returns the final answer.

The example assumes valid settings, model replies, and tool arguments.
Python exceptions surface directly so you can see where a run stopped.

## Features

- **Project instructions** — the agent loads shared rules from `AGENTS.md`. You can ask it to propose edits with `instructions_write`.
- **Memory** — background review checks user facts against their source message. Each new topic has a Markdown file and a link in `MEMORY.md`.
- **Planning** — `todo_write` replaces a flat list of `{content, status}` (`pending` | `in_progress` | `completed`). The current list is shown each turn. No ids or dependency graph.
- **Subagents** — `subagent` starts a child with the same `run()` loop and returns the child's name immediately (async). `subagent_wait` blocks for that child's final text (sync). Depth cap is 1: children cannot spawn further children. Concurrent children are capped (default 8). A child uses the parent's model unless you pass a model override.
- **Streaming** — the model client reports text and tool-call deltas as they arrive. The loop only acts once a turn is complete. Streaming is observation, not a second control path.

Two demo tools are included so the loop is real: `get_time` and a sandboxed `calc` (arithmetic via the AST, never `eval`).

## How to run

Use Python 3.11 or newer. On Windows, `get_time` uses the `tzdata` package for
time zones. From the project directory in PowerShell, run

```powershell
python -m pip install tzdata
python tests/test_agent.py
python tests/test_memory.py
```

### Connect an ACP client

The terminal and [ACP server](agent/acp_server.py) use the same [ChatSession](agent/session.py).
The server is an optional entry point for [Agent Client Protocol v1](https://agentclientprotocol.com/protocol/v1/prompt-turn).
Install its dependencies once in this project's virtual environment.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[acp]"
.\.venv\Scripts\python.exe -B tests/test_acp.py
```

**Minimal Agent GUI** is a separate Electron project. Open its sibling folder in VS Code
and press **F5**, or run `npm.cmd start` from that folder. The GUI starts the ACP server
automatically. This Python project can also serve other local ACP clients. Configure
the installed `.venv\Scripts\minimal-agent-acp.exe` as the command, or launch
`python -m agent.acp_server` from this folder. Standard input and output carry JSON-RPC
messages. Use `python -m agent` for the interactive terminal.

The client initializes the connection and supplies an absolute project directory in
`session/new`. Each session has separate history and a plan. The selected directory
determines the location of `AGENTS.md` and `MEMORY.md`. The server supports text
prompts, streamed text and tool updates, permission requests, cancellation, listing
and deletion. Chat sessions last for the lifetime of the agent process.

The optional `_minimal-agent/read_note` method accepts a session ID and the name
of either Markdown file. It is advertised in the agent's capability metadata.
The ACP server sends model choices in `session/new` under `configOptions`. Before
the next prompt, the GUI uses `session/set_config_option` to switch that chat's
model and endpoint. All models share one tool registry. New chats default to
DeepSeek Flash when available. No API key crosses ACP.

**Switching keeps the chat history.** If you switch from Gemma to DeepSeek or Gemini,
the next send includes earlier messages and tool results in the cloud request.
Use a new chat to keep the earlier conversation separate. Saved instructions
and notes still apply across chats in the same workspace.

### Measurements for each reply

[metrics.py](agent/metrics.py) combines usage for the main agent's model calls.
Each completed call is one loop, including the follow-up after a tool result.
The ACP prompt response carries the summary in `_meta["minimal-agent/metrics"]`.
The GUI measures elapsed time from Send through completion, including tool
execution and approvals. Token totals exclude independent requests inside
tools, memory extraction and child agents.

Input includes fresh tokens, cache writes and cache reads. Prefill counts
fresh processing. Output includes reasoning when the provider counts it.
Total is input plus output. Each loop reports its own context, so a repeated
prefix can contribute cached input several times.

The GUI uses llama-server's prompt and generation timings when available.
For other streams it estimates prefill using time to first output and decode
using first to last output. These include network effects. Across multiple
calls the rate is total tokens divided by total time for that phase.
When Gemma omits reasoning usage, the agent can estimate it with the local
`/tokenize` endpoint. Only the count goes to the GUI.

The [original memory plan](docs/Memory-Improvement-Plan.docx) sketches the design.
See [Keep notes between chats](#keep-notes-between-chats) for the implementation.

### Interactive chat

In VS Code, select **Agent** and press **F5**. Type a question at `You>` in
the integrated terminal and press Enter. The reply streams after `Agent>`.
Tool names appear in brackets.

```text
You> Use calc to multiply 19 by 6. Reply with the number only.
Agent> [calc] 114

You> Now add 5 to that result. Just the number.
Agent> [calc] 119

You> /exit
```

The session keeps messages, tool results, and the current plan for follow-up
questions. Type `/exit` or press Ctrl+C to finish. Saved project instructions
and personal notes carry over to the next chat.

Both F5 and the CLI default to DeepSeek-direct Flash through Tencent TokenHub.
With your Tencent key set in `OPENAI_API_KEY`, start a chat in PowerShell.

```powershell
python -m agent
```

The optional `OPENAI_BASE_URL` and `OPENAI_MODEL` overrides apply to DeepSeek
and the OpenAI-compatible provider. Gemini uses its own settings.

### Gemini 4 Carbon

Google lists [Gemini 4 Carbon](https://ai.google.dev/gemini-api/docs/pricing#gemini-4-carbon)
as a paid model. The key's Google project needs paid API access.

1. Copy the key from [Google AI Studio](https://aistudio.google.com/apikey).
2. In Windows, open **Edit environment variables for your account**. Under
   **User variables**, select **New** and enter `GEMINI_API_KEY` as the name.
   Paste the key as the value. Leave the Tencent key in `OPENAI_API_KEY`.
3. Select **Gemini 4 Carbon** beside Send, or run this from the Python project.
   If Gemini was already selected, restart the app to load the key.

An explicit `GEMINI_API_KEY` in the launching process takes priority. On Windows,
when the launcher has no copy, the agent reads the saved user variable when
selecting Gemini. A Gemini 403 in the GUI tells you whether a key was sent.

```powershell
.\.venv\Scripts\python.exe -m agent --provider gemini
```

Try `Use calc to multiply 19 by 6.` The agent handles the tool and sends
its result back to Gemini. [gemini.py](agent/gemini.py) uses Google's
[streaming REST API](https://ai.google.dev/api/generate-content) directly
with the `gemini-4-carbon` model ID. No Google SDK installation is needed.
The model gets the system prompt, workspace notes, history and tool results.
Use a separate workspace for public examples.

### Set project instructions

The agent reads `AGENTS.md` in the working directory when a chat starts.
It includes those rules in the parent and child agents' prompts. Ask the
parent to add, change, or remove a rule in chat.

```text
You> Add a rule to AGENTS.md to use metric units in examples.
Agent> [instructions_write]
Proposed AGENTS.md
- Use metric units in examples.
Save these project instructions? [y/N] y
```

Review the **entire proposed file** before you approve it. Typing `y` saves
the new text and applies it on the next model call. Pressing Enter keeps the
existing file. Child agents can read the rules but cannot request edits.

### Keep notes between chats

The CLI and GUI use the same [ChatSession](agent/session.py). Open **Memory trace**
under a GUI reply and expand a row to see the actual data at each stage.

1. [MemoryStore.get_index](agent/memory.py) loads topic names and short descriptions
   from the index for each prompt. The chat model chooses which keys to open via
   `memory_read(key)`. Python filters versions by the user's time scope. Old value
   previews and handwritten inline bodies stay out of the index sent to the model.
   A missing key argument returns the index. The memory panel can still show full notes.
   Expand **MemoryStore.get_index** and **MemoryStore.read** to compare the two inputs.
2. After a successful reply, [MemoryManager](agent/memory_manager.py) queues one
   review of the direct user message. A single worker processes the queue in order.
   Cancelled or failed replies, child tasks and tool iterations do not start reviews.
3. [MemoryExtractor](agent/memory_extractor.py) makes a separate, tool-free request
   with [examples](agent/memory_prompts.py), the latest message and up to 200 topic
   names. It returns a JSON list of proposals. The assistant's answer, older messages,
   project instructions and note bodies stay out of this request.
4. The manager checks quotes against the message. It combines Python rules for
   common explicit goals, language preferences and forgetting with extractor
   candidates and any `memory_write` proposals. It decides `ADD`, `SUPERSEDE`, `EXPIRE`, `DELETE`,
   `NO_CHANGE` or `REJECT`. A tool call alone never confirms a save. A failed model
   request leaves the reply available and Python can still check the other proposals.
5. The store writes one versioned Markdown file per topic under `memory/`. The root `MEMORY.md`
   remains the index. Both paths are Git ignored. Older inline sections and plain
   topic files are readable without migration. Their file modification time is an
   estimated start date. The first change converts only that topic to versions.
   Clearing the index makes linked files invisible but leaves those files on disk.
   Ask to forget a specific topic to remove its entry and file.

Try these messages in order, waiting for each review to finish.

| Message | Expected change in an empty workspace |
| --- | --- |
| My goal is to learn agent design, preferably in Python. How can you help? | Learning goal and programming language |
| I prefer Python. | No duplicate write |
| I now prefer TypeScript. | End the Python version and start TypeScript at the same instant |
| Show my programming language history. | Recall both versions and their dates |
| I no longer prefer TypeScript. | End the current version and preserve both versions on disk |
| Forget my programming language. | Permanently remove all versions of that topic and keep the learning goal |
| /dream | Consolidate duplicates locally and report any conflicting pairs |

The manual `/dream` command expires matching topic aliases with equal values. It keeps
ambiguous conflicts for inspection and does not call a model. `/exit` drains queued
reviews. A prompt sent before a review finishes may see the previous saved state.
The same chat still contains its conversation history after a topic is forgotten.

### Validity and historical recall

Each version records the value, a source quote, a start time, an optional end
time and a reason for ending. A version applies when `valid_from <= at` and
`valid_until` is absent or `at < valid_until`. The active view is computed at
read time, so expiry works even when the app was closed. A retracted fact
(`I never preferred Python.`) stays visible for inspection in the GUI and is
excluded from past and present model recall.

- Use ISO dates or timestamps. `I prefer Python until 2090-02-01.` ends at
  local midnight as February begins. `through 2090-02-01` includes that whole day.
  Offset-free times use the computer's local time zone. The store writes UTC.
- `I prefer Rust from 2090-03-01 until 2090-04-01.` schedules a future version.
  Review rejects an earlier start that would replace a later saved version.
- Ask `Which programming language did I prefer on 2026-12-10?` for a snapshot
  at local midnight. Use a timestamp for changes within the day. `Yesterday` and
  `last week` look back one and seven days respectively. The `memory_read` tool
  accepts `as_of` and `history` for historical questions. Ordinary prompts and
  the default ACP read see current facts only.
- In the GUI, **Memory → Active memories** shows the versions in effect now.
  **Memory history** shows prior and scheduled versions. The GUI requests
  `includeVersions: true` on the read-only ACP note extension.

By default the extractor follows the chat model. Each eligible reply can cost one
additional request. In the GUI choose **Memory → Memory extractor for this chat**.
Choosing a cloud reviewer sends the latest message and topic names to that provider.
In the CLI you can choose a specific model or use proposals only.

```powershell
python -m agent --memory-model gemma-4-E4B-it-Q4_0.gguf
python -m agent --provider gemma --memory-model same
python -m agent --memory-model manual
```

`manual` validates only tool proposals and makes no extra model call. Python callers
using the low-level `run()` also get proposal validation. Use `ChatSession.ask()`
for the background extractor and call `session.manager.close()` before exiting.
Child tasks keep temporary notes. Personal notes are separate from the approval
flow for `AGENTS.md`. Leave credentials out of chats and files. Filtering common
sensitive phrases and validating exact quotes cannot verify every semantic claim.

[Trace events](agent/memory_trace.py) include a call ID, start time, elapsed
milliseconds, inputs and outputs. The GUI opts in with `minimal-agent/exchange`
in the ACP text block metadata. `minimal-agent/memory` updates carry the same
exchange ID after the reply finishes. Traces are transient. They omit request
headers, private reasoning and raw exception bodies.

## Build PowerPoint and HTML files

The parent agent can generate files with every chat provider. Start Docker Desktop
in Linux container mode. Build the local image once from the repository root.

```powershell
docker build -t minimal-agent-artifacts:1 -f sandbox/Dockerfile sandbox
python -m agent
```

Try “Create a three-slide PowerPoint about the agent loop. Include an editable
diagram. Render, review and export it.” Or ask for “A responsive single-file HTML
page that explains this loop. Check both desktop and mobile before export.”

| Tool | What you can inspect |
| --- | --- |
| `run_code(skill="pptx")` or `run_code(skill="html")` | The on-demand guide. This call runs no script. |
| `run_code(code=...)` | Complete Python, console output, exit code and created files. Each execution gets a new version. |
| `render_file(path="deck.pptx")` | LibreOffice converts to PDF, then Poppler renders each slide. For HTML, Playwright uses Chromium at desktop and mobile widths. |
| `review_visuals(path=...)` | Slide bounds or page overflow and missing resources, plus optional screenshot review. |
| `export_file(path=...)` | A reviewed PPTX, standalone HTML or ZIP with the page and local web assets. |

The model receives results after each call and can correct the code up to three
times per prompt. A rerun replaces the entire active set and requires fresh checks.
Export blocks known issues while corrections remain. After the last attempt any
remaining findings travel with the result. The model still has to call the tools.
Layout checks alone cannot guarantee legibility or correct facts.

The CLI prints the chat folder. By default it lives in
`%USERPROFILE%\MinimalAgentWorkspace\<session-id>`. Override the parent folder with
`MINIMAL_AGENT_ARTIFACTS` in the launch environment. The project folder is separate.
Each chat keeps an optional read-only `input` folder, versioned `generate.py`,
`output` and preview folders, and `exports`. Keep the input folder limited to files
you want the model to use. Script output can enter model history. Local files remain
on disk after closing a chat. Review generated files before opening them externally.

[The worker](agent/sandbox.py) runs as an unprivileged user with no network,
a read-only container filesystem, resource limits and a single writable output
mount. The host supplies no provider credentials to this container. The Python
agent handles model requests separately. Docker is required for execution.

Visual review defaults to **Structural checks only**. Use
`python -m agent --vision-model gemma` for a local llama-server configured for
images or `--vision-model gemini` to send the rendered pages to Google using
`GEMINI_API_KEY`. Cloud reviews can incur charges even with a local chat model.
Review batches contain up to three PNGs and a fixed prompt. Missing image support
produces a warning without switching providers.

Run `python -B tests/test_artifacts.py` for offline tests. Set
`$env:AGENT_REAL_DOCKER='1'` first to include live generation, rendering and
export of both document types in a temporary folder.

## Web search

The default registry exposes fourteen tools to the parent. Both search tools are
ordinary functions in [web_search.py](agent/web_search.py). The model can
choose either, both, or neither on each turn. Expand a search in the GUI to
see the service and results.

| Tool | What happens |
| --- | --- |
| `web_search_bing(query)` | Python runs curl locally and sends the query to Bing RSS. No API key is required. |
| `web_search_deepseek(query)` | Python sends a separate authenticated Messages request to Tencent TokenHub. The request uses DeepSeek Flash with native search and consumes model tokens. |

Both tools send the model-generated query over the internet. The search
requests omit the chat transcript and project notes. Keep sensitive details
out of search terms. Both tools return up to five titles, URLs and snippets.
The model receives the local date each turn. The prompt asks it to check
the place and time, cite sources and try the other tool once if results
are missing, stale or unrelated. The model decides based on the question
and the user's preferences. Each switch is a separate tool call in the GUI.

curl retries a transient Bing failure once. Expand the result to see a
timeout, HTTP status, curl error code or invalid feed message. Bing can
also return valid RSS about an unrelated topic.

TokenHub search uses `TOKENHUB_API_KEY` when set. A standard TokenHub setup
can reuse the Tencent key in `OPENAI_API_KEY`. Gemma's local inference request
has no key. Removing DeepSeek from `ACP_MODELS` changes only the picker.
To disable the cloud search tool, remove its registration in
`register_web_search()`. An authentication failure returns a tool result.
The model can still choose Bing. Neither search handler calls the other.

### Try both tools from a local chat

With llama-server running Gemma 4 E4B at `http://127.0.0.1:8086/v1`, select
**Gemma 4** in the GUI or start a local terminal session.

```powershell
python -m agent --provider gemma
```

```text
You> Use web_search_bing to find python.org and cite its homepage.
You> Use web_search_deepseek to find the Python tutorial and cite its URL.
```

Only the separate [TokenHub search request](https://cloud.tencent.com/document/product/1823/132248)
declares `web_search_20250305`. The handler returns the actual search results
to the calling model. See `test_both_chats_can_choose_deepseek_search`.

The optional `--provider openai` selects the Chat Completions client with
the same tools. Its defaults are `https://api.openai.com/v1` and `gpt-4o-mini`.
Use a dedicated `TOKENHUB_API_KEY` for DeepSeek search with this provider.

## Environment variables

| Variable          | Meaning                                                                 |
| ----------------- | ----------------------------------------------------------------------- |
| `OPENAI_API_KEY`  | Tencent TokenHub key by default, or an OpenAI key for `--provider openai`. |
| `GEMINI_API_KEY`  | Google AI Studio key for Gemini 4 Carbon. |
| `TOKENHUB_API_KEY` | Optional dedicated key for the DeepSeek search tool. |
| `OPENAI_BASE_URL` | Defaults to `https://tokenhub.tencentmaas.com/v1` for DeepSeek.         |
| `OPENAI_MODEL`    | Defaults to `deepseek/deepseek-flash` for DeepSeek.                     |
| `GEMMA_PORT`      | Local llama-server port, default `8086`. Gemma always uses loopback.    |

`AgentConfig` also has `max_turns` (20), `max_subagent_depth` (1), `max_active_subagents` (8), `request_timeout`, `subagent_wait_timeout`, and `memory_path` (defaults to `Path("MEMORY.md")`).

## Layout

```
agent/
  session.py    Conversation state shared by the CLI and ACP server.
  acp_server.py ACP sessions, streaming updates and approval requests.
  acp_io.py     Cancellable I/O for the synchronous agent loop.
  loop.py       The run() loop — start here.
  metrics.py    Per-call measurements and reply totals.
  client.py     ModelClient protocol, stream reader and Chat Completions client.
  deepseek.py   Messages API streaming for DeepSeek and local Gemma.
  gemini.py     Gemini streaming, signed function calls and token usage.
  web_search.py Shared Bing RSS and DeepSeek search tools.
  tools.py      ToolRegistry and ToolContext.
  hooks.py      HookList, ChatHook and PrintHook for observing the loop.
  config.py     AgentConfig.
  instructions.py  Load AGENTS.md and review proposed changes in chat.
  memory.py     MemoryStore + memory tools.
  memory_extractor.py  One isolated model call for candidate facts.
  memory_manager.py    Ordered reviews, validation and manual consolidation.
  memory_prompts.py    Shared policy and examples.
  memory_trace.py      Per-exchange input and output events.
  memory_time.py       Version intervals, historical queries and the Markdown format.
  planning.py   TodoList + todo_write.
  subagents.py  SubagentManager + subagent / subagent_wait.
  builtins.py   get_time and calc.
  prompt.py     Per-turn system prompt (memory + plan prepended).
  factory.py    Build the model client and shared tool registry.
  __main__.py   CLI.
tests/test_agent.py
```

## Where to add things later

**A new tool.** Register it; do not edit the loop.

```python
from agent.factory import build_default_registry
from agent.tools import ToolContext

registry = build_default_registry()

@registry.tool(
    "echo",
    "Echo text back.",
    {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
)
def echo(ctx: ToolContext, text: str) -> str:
    return text
```

Or `registry.register(name, description, parameters, handler)`. Put extra shared state on `ToolContext.extras` (or add a field) rather than using globals.

**A new hook.** Implement only the methods you need (`before_turn`, `after_turn`, `after_tool`, `on_delta`, `on_agent_start`, `on_agent_end`) and `hooks.add(your_hook)`. Hooks must not make control-flow decisions — the loop still decides when to call tools and when to stop.

**A new model backend.** Implement `ModelClient.complete(messages, tools, *, model=None, on_delta=None) -> AssistantTurn`. Stream through `on_delta` if you can, but only return after the turn is fully assembled. Register the client in `build_model_client()` in [factory.py](agent/factory.py). The CLI uses Python's standard `urllib` library. The ACP server supplies a cancellable HTTP stream.

**Temporary memory.** Pass `AgentConfig(memory_path=None)` in Python to keep notes in memory for one run.

**Changing limits.** Set fields on `AgentConfig`. The loop removes `subagent` and `subagent_wait` at the depth limit. The manager caps the number of active children.

## Handoff: async vs wait

`subagent` is fire-and-forget: the tool result is the child's name, and the parent may keep working — even finish — before the child does.

`subagent_wait` is the explicit sync handoff: the parent turn blocks until the child's final text is available, then that text is the tool result in the parent's context.

A child is a full `run()` loop with its own memory and plan. The prompt you pass is the handoff; results are not a typed schema.
