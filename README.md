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
- **Memory** — `memory_write` and `memory_read` work with sections in `MEMORY.md`. Notes persist automatically.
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
The model and tool names appear in the new session's metadata. No API key is sent
over ACP. The server uses the same DeepSeek configuration as the CLI.

The [memory improvement plan](docs/Memory-Improvement-Plan.docx) describes future work.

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

When switching providers, use a key for the selected endpoint. The optional
`OPENAI_BASE_URL` and `OPENAI_MODEL` overrides take precedence over the defaults.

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

Start the agent from your project directory. Both F5 and `python -m agent`
load `MEMORY.md` from the working directory at startup. Memory starts empty.
The model decides when to call `memory_write`. It looks for lasting preferences,
corrections, decisions, and useful references you share directly. You don't
have to say "remember". The prompt tells the model to skip ordinary questions,
temporary tasks, and sensitive information. The first write creates the file
if it's missing.

```markdown
# Memory

## User Preferences
- Prefer short answers.
- Show examples in Python.

## Favorite Number
42
```

Each unique `##` heading is a note name. For example, `memory_read` with the
key `User Preferences` returns the two bullets above. With no key, it returns
the whole document. `memory_write` creates a section or replaces its entire
body. Use `###` for subheadings. You can also edit the file between chats.

Try typing `I prefer Python for code examples.` at `You>`. After
`[memory_write]` appears, type `/exit`, restart the agent, and ask
`Which language do I prefer for code examples?`

Git ignores the project's `MEMORY.md`. The parent agent sends the notes to
the model on every turn, so keep secrets out of the file. Each child starts
with its own temporary notes.

## Server-side web search

In a DeepSeek chat, try this question.

```text
You> Search the web for the latest Python release and cite python.org.
```

The DeepSeek client declares one built-in tool on the
[TokenHub Messages API](https://cloud.tencent.com/document/product/1823/132248).

```json
{"type": "web_search_20250305", "name": "web_search", "max_uses": 10}
```

DeepSeek decides when to search and runs up to ten searches per model request.
The CLI displays `[web_search]` when the server starts a search. The same stream
carries the reply. No local browser or separate search key is needed.

To trace this path, see `test_deepseek_web_search_stays_on_the_server`. In
[`_read_turn()`](agent/deepseek.py), a `server_tool_use` event updates the
display. Only a `tool_use` block creates a Python `ToolCall` for the loop.
The parent has eight local tools in addition to server-side search.

The optional `--provider openai` selects the Chat Completions client with
local tools only. Its defaults are `https://api.openai.com/v1` and `gpt-4o-mini`.

## Environment variables

| Variable          | Meaning                                                                 |
| ----------------- | ----------------------------------------------------------------------- |
| `OPENAI_API_KEY`  | Key for the selected provider. Use a Tencent TokenHub key by default.   |
| `OPENAI_BASE_URL` | Defaults to `https://tokenhub.tencentmaas.com/v1` for DeepSeek.         |
| `OPENAI_MODEL`    | Defaults to `deepseek/deepseek-flash` for DeepSeek.                     |

`AgentConfig` also has `max_turns` (20), `max_subagent_depth` (1), `max_active_subagents` (8), `request_timeout`, `subagent_wait_timeout`, and `memory_path` (defaults to `Path("MEMORY.md")`).

## Layout

```
agent/
  session.py    Conversation state shared by the CLI and ACP server.
  acp_server.py ACP sessions, streaming updates and approval requests.
  acp_io.py     Cancellable I/O for the synchronous agent loop.
  loop.py       The run() loop — start here.
  client.py     ModelClient protocol, stream reader and Chat Completions client.
  deepseek.py   DeepSeek-direct Messages client with server-side web search.
  tools.py      ToolRegistry and ToolContext.
  hooks.py      HookList, ChatHook and PrintHook for observing the loop.
  config.py     AgentConfig.
  instructions.py  Load AGENTS.md and review proposed changes in chat.
  memory.py     MemoryStore + memory tools.
  planning.py   TodoList + todo_write.
  subagents.py  SubagentManager + subagent / subagent_wait.
  builtins.py   get_time and calc.
  prompt.py     Per-turn system prompt (memory + plan prepended).
  factory.py    build_default_registry().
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

**A new model backend.** Implement `ModelClient.complete(messages, tools, *, model=None, on_delta=None) -> AssistantTurn`. Stream through `on_delta` if you can, but only return after the turn is fully assembled. Pass your client into `run(...)`. Both bundled clients use Python's standard `urllib` library.

**Temporary memory.** Pass `AgentConfig(memory_path=None)` in Python to keep notes in memory for one run.

**Changing limits.** Set fields on `AgentConfig`. The loop removes `subagent` and `subagent_wait` at the depth limit. The manager caps the number of active children.

## Handoff: async vs wait

`subagent` is fire-and-forget: the tool result is the child's name, and the parent may keep working — even finish — before the child does.

`subagent_wait` is the explicit sync handoff: the parent turn blocks until the child's final text is available, then that text is the tool result in the parent's context.

A child is a full `run()` loop with its own memory and plan. The prompt you pass is the handoff; results are not a typed schema.
