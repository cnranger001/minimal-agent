"""Unit tests: a scripted model double, no network, no API key.

Run from the repo root:

    python tests/test_agent.py
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import threading
from collections.abc import Sequence
from contextlib import chdir, contextmanager, redirect_stdout
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlsplit

# Make the package importable without installation.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.__main__ import main as cli_main  # noqa: E402
from agent.builtins import _safe_eval  # noqa: E402
from tests.scripted_client import ScriptedClient  # noqa: E402
from agent.config import GEMINI_CARBON, GEMMA_4, GEMMA_BASE_URL, AgentConfig  # noqa: E402
from agent.deepseek import _read_turn  # noqa: E402
from agent.gemini import GeminiClient  # noqa: E402
from agent.metrics import measure, summarize  # noqa: E402
from agent.factory import build_default_registry  # noqa: E402
from agent.hooks import HookList  # noqa: E402
from agent.loop import run  # noqa: E402
from agent.memory import MemoryStore  # noqa: E402
from agent.types import AssistantTurn, Message, StreamDelta, ToolCall, ToolSpec  # noqa: E402


def main(args):
    # These fixtures script chat calls only. Automatic review has its own tests.
    return cli_main([*args, "--memory-model", "manual"])


def _config(*, memory_path=None, project_instructions="", **kwargs) -> AgentConfig:
    return AgentConfig(
        model="scripted", api_key="", memory_path=memory_path,
        project_instructions=project_instructions, **kwargs,
    )


@contextmanager
def _temporary_project():
    """Keep CLI tests away from the real project instructions and user notes."""
    with TemporaryDirectory() as directory, chdir(directory):
        yield


def _run(script, *, config=None, hooks=None, memory=None, todos=None, depth=0, name="parent") -> str:
    return run(
        "test-goal",
        config=config or _config(),
        client=script if isinstance(script, ScriptedClient) else ScriptedClient(script),
        registry=build_default_registry(),
        hooks=hooks,
        memory=memory,
        todos=todos,
        depth=depth,
        name=name,
    )


# ---------------------------------------------------------------------------
# Built-in tools
# ---------------------------------------------------------------------------


def test_calc_sandbox_accepts_arithmetic() -> None:
    assert _safe_eval("2 + 3 * 4") == 14
    assert _safe_eval("(8 // 3) + 1") == 3
    assert _safe_eval("-5 + 2") == -3


def test_calc_sandbox_rejects_calls_and_names() -> None:
    try:
        _safe_eval("__import__('os').system('echo pwned')")
    except ValueError:
        pass
    else:
        raise AssertionError("calc must not evaluate function calls")
    try:
        _safe_eval("foo + 1")
    except ValueError:
        pass
    else:
        raise AssertionError("calc must not evaluate names")


def test_get_time_and_calc_through_the_loop() -> None:
    script = [
        AssistantTurn(
            tool_calls=[ToolCall(id="t1", name="get_time", arguments={"timezone": "UTC"})]
        ),
        AssistantTurn(
            tool_calls=[ToolCall(id="t2", name="calc", arguments={"expression": "6 * 7"})]
        ),
        AssistantTurn(content="The product is 42."),
    ]
    client = ScriptedClient(script)
    answer = _run(client)
    assert "42" in answer
    tool_results = [m.content for m in client.calls[-1]["messages"] if m.role == "tool"]
    timestamp, product = tool_results
    assert timestamp.endswith(" (UTC)")
    assert datetime.fromisoformat(timestamp.removesuffix(" (UTC)")).utcoffset() == timedelta(0)
    assert product == "42"


# ---------------------------------------------------------------------------
# Memory and planning in the per-turn context
# ---------------------------------------------------------------------------


def test_memory_is_prepended_after_write() -> None:
    seen: list[str] = []

    def respond(messages: Sequence[Message], tools: Sequence[ToolSpec], model: str | None) -> AssistantTurn:
        seen.append(messages[0].content or "")
        last = messages[-1]
        if last.role == "user":
            return AssistantTurn(
                tool_calls=[
                    ToolCall(
                        id="m1",
                        name="memory_write",
                        arguments={"key": "favorite", "value": "Frank"},
                    )
                ]
            )
        if last.role == "tool":
            return AssistantTurn(content="Noted.")
        return AssistantTurn(content="?")

    client = ScriptedClient(respond)
    answer = _run(client)
    assert answer == "Noted."
    assert len(seen) == 2
    assert "Frank" not in seen[0]
    assert "# Memory\n\n## favorite\nFrank" in seen[1]


def test_todo_write_is_shown_each_turn() -> None:
    seen: list[str] = []

    def respond(messages: Sequence[Message], tools: Sequence[ToolSpec], model: str | None) -> AssistantTurn:
        seen.append(messages[0].content or "")
        last = messages[-1]
        if last.role == "user":
            return AssistantTurn(
                tool_calls=[
                    ToolCall(
                        id="p1",
                        name="todo_write",
                        arguments={
                            "items": [
                                {"content": "research", "status": "completed"},
                                {"content": "write tests", "status": "in_progress"},
                            ]
                        },
                    )
                ]
            )
        return AssistantTurn(content="Plan is up to date.")

    _run(ScriptedClient(respond))
    assert "## Plan" in seen[1]
    assert "[x] research (completed)" in seen[1]
    assert "[~] write tests (in_progress)" in seen[1]


def test_memory_read_tool() -> None:
    memory = MemoryStore(None)
    memory.write("city", "Shanghai")
    script = [
        AssistantTurn(tool_calls=[
            ToolCall(id="r1", name="memory_read", arguments={"key": "city"}),
            ToolCall(id="r2", name="memory_read", arguments={}),
        ]),
        AssistantTurn(content="city was read"),
    ]
    client = ScriptedClient(script)
    _run(client, memory=memory)
    results = [m.content for m in client.calls[-1]["messages"] if m.role == "tool"]
    assert results == ["city: Shanghai", "# Memory\n\n## city\nShanghai"]


# ---------------------------------------------------------------------------
# Subagents: async start, sync wait, depth cap, concurrency cap
# ---------------------------------------------------------------------------


def test_subagent_async_start_and_wait() -> None:
    def respond(messages: Sequence[Message], tools: Sequence[ToolSpec], model: str | None) -> AssistantTurn:
        names = {t.name for t in tools}
        last = messages[-1]
        # Child: no delegate tools, just answer.
        if "subagent" not in names:
            return AssistantTurn(content="def test_add(): assert add(1, 2) == 3")
        if last.role == "user":
            return AssistantTurn(
                tool_calls=[
                    ToolCall(
                        id="s1",
                        name="subagent",
                        arguments={
                            "prompt": "Write a one-line unit test for add(a, b).",
                            "description": "unit-tests",
                            "model": "child-model",
                        },
                    )
                ]
            )
        if last.role == "tool" and last.name == "subagent":
            return AssistantTurn(
                tool_calls=[
                    ToolCall(id="w1", name="subagent_wait", arguments={"name": last.content})
                ]
            )
        if last.role == "tool" and last.name == "subagent_wait":
            return AssistantTurn(content=f"Child wrote: {last.content}")
        return AssistantTurn(content="unexpected")

    client = ScriptedClient(respond)
    answer = _run(client)
    assert "def test_add()" in answer
    # The start tool itself must return a name, not the child's answer.
    start_results = []
    for call in client.calls:
        for msg in call["messages"]:
            if msg.role == "tool" and msg.name == "subagent":
                start_results.append(msg.content)
    assert start_results, "parent should have seen a subagent start result"
    assert "def test_add()" not in (start_results[0] or "")
    assert "unit-tests" in (start_results[0] or "")
    # Optional model override is passed through to the child complete() call.
    child_calls = [c for c in client.calls if all(t.name != "subagent" for t in c["tools"])]
    assert child_calls, "child should have called the model"
    assert child_calls[0]["model"] == "child-model"


def test_child_does_not_receive_subagent_tools() -> None:
    saw_child_tools = threading.Event()
    child_tool_names: list[set[str]] = []

    def respond(messages: Sequence[Message], tools: Sequence[ToolSpec], model: str | None) -> AssistantTurn:
        names = {t.name for t in tools}
        if "subagent" not in names:
            assert "Use metric units." in messages[0].content
            child_tool_names.append(names)
            saw_child_tools.set()
            return AssistantTurn(content="done myself")
        last = messages[-1]
        if last.role == "user":
            return AssistantTurn(
                tool_calls=[
                    ToolCall(
                        id="s1",
                        name="subagent",
                        arguments={"prompt": "Do the work.", "description": "worker"},
                    )
                ]
            )
        if last.role == "tool" and last.name == "subagent":
            return AssistantTurn(
                tool_calls=[ToolCall(id="w1", name="subagent_wait", arguments={"name": last.content})]
            )
        return AssistantTurn(content="parent done")

    _run(ScriptedClient(respond), config=_config(project_instructions="Use metric units."))
    assert saw_child_tools.is_set()
    assert child_tool_names
    assert "subagent" not in child_tool_names[0]
    assert "subagent_wait" not in child_tool_names[0]
    assert "instructions_write" not in child_tool_names[0]
    # The child still gets the other core tools.
    assert "calc" in child_tool_names[0]
    assert "memory_write" in child_tool_names[0]


def test_concurrent_subagent_cap() -> None:
    release = threading.Event()

    def respond(messages: Sequence[Message], tools: Sequence[ToolSpec], model: str | None) -> AssistantTurn:
        names = {t.name for t in tools}
        if "subagent" not in names:
            release.wait(timeout=2)
            return AssistantTurn(content="slow child")
        last = messages[-1]
        if last.role == "user":
            # Two starts in one turn, executed sequentially. The first is
            # still running when the second is attempted.
            return AssistantTurn(
                tool_calls=[
                    ToolCall(
                        id="a",
                        name="subagent",
                        arguments={"prompt": "first", "description": "one"},
                    ),
                    ToolCall(
                        id="b",
                        name="subagent",
                        arguments={"prompt": "second", "description": "two"},
                    ),
                ]
            )
        return AssistantTurn(content="looked at both starts")

    client = ScriptedClient(respond)
    try:
        answer = _run(client, config=_config(max_active_subagents=1))
        assert answer == "looked at both starts"
        start_results = [
            m.content
            for m in client.calls[-1]["messages"]
            if m.role == "tool" and m.name == "subagent"
        ]
        assert len(start_results) == 2
        assert start_results[0] and not start_results[0].startswith("error:")
        assert start_results[1] is not None and start_results[1].startswith("error:")
        assert "cap is 1" in start_results[1]
    finally:
        release.set()


# ---------------------------------------------------------------------------
# Loop mechanics: turn cap, streaming, hooks
# ---------------------------------------------------------------------------


def test_turn_cap_stops_the_loop() -> None:
    script = [
        AssistantTurn(tool_calls=[ToolCall(id="c1", name="calc", arguments={"expression": "1"})]),
        AssistantTurn(tool_calls=[ToolCall(id="c2", name="calc", arguments={"expression": "2"})]),
        AssistantTurn(tool_calls=[ToolCall(id="c3", name="calc", arguments={"expression": "3"})]),
    ]
    answer = _run(ScriptedClient(script), config=_config(max_turns=2))
    assert "Turn cap reached after 2 turns" in answer


def test_streaming_deltas_and_hooks_are_observed() -> None:
    events: list[str] = []

    class Recorder:
        def on_agent_start(self, *, goal: str, depth: int, name: str) -> None:
            events.append(f"start:{name}:{goal}")

        def before_turn(self, *, messages, turn_index, depth, name) -> None:
            events.append(f"before:{turn_index}")

        def on_delta(self, delta: StreamDelta, *, depth: int, name: str) -> None:
            if delta.text:
                events.append(f"delta:{delta.text}")

        def after_tool(self, *, call: ToolCall, result: str, depth: int, name: str) -> None:
            events.append(f"tool:{call.name}:{result}")

        def after_turn(self, *, turn: AssistantTurn, turn_index: int, depth: int, name: str) -> None:
            events.append(f"after:{turn_index}")

        def on_agent_end(self, *, answer: str, depth: int, name: str) -> None:
            events.append(f"end:{answer}")

    hooks = HookList()
    hooks.add(Recorder())
    script = [
        AssistantTurn(tool_calls=[ToolCall(id="c1", name="calc", arguments={"expression": "1+1"})]),
        AssistantTurn(content="Two"),
    ]
    answer = _run(ScriptedClient(script), hooks=hooks)
    assert answer == "Two"
    assert events[0].startswith("start:parent:")
    assert "before:0" in events
    assert "tool:calc:2" in events
    assert "delta:Two" in events
    assert events[-1] == "end:Two"


def test_chat_keeps_history_and_memory_between_prompts() -> None:
    note = ToolCall(id="m1", name="memory_write", arguments={"key": "city", "value": "Shanghai"})
    client = ScriptedClient([
        AssistantTurn(tool_calls=[note]),
        AssistantTurn(content="Saved."),
        AssistantTurn(content="Your city is Shanghai."),
    ])
    prompts = io.StringIO("\nRemember my city is Shanghai.\nWhich city?\n/exit\n")
    output = io.StringIO()
    with (
        _temporary_project(),
        patch("sys.stdin", prompts),
        patch("agent.__main__.build_model_client", return_value=client),
        redirect_stdout(output),
    ):
        assert main(["--model", "demo"]) == 0

    assert len(client.calls) == 3
    follow_up = client.calls[-1]
    assert follow_up["model"] == "demo"
    assert {tool.name for tool in follow_up["tools"]} == build_default_registry().names()
    messages = follow_up["messages"]
    assert [m.role for m in messages] == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert "- city" in messages[0].content and "Shanghai" not in messages[0].content
    assert messages[1].content == "Remember my city is Shanghai."
    assert messages[2].tool_calls == [note] and messages[3].tool_call_id == "m1"
    assert messages[4].content == "Saved."
    assert messages[5].content == "Which city?"
    text = output.getvalue()
    assert "You> " in text and "[memory_write]" in text
    assert text.count("Saved.") == text.count("Your city is Shanghai.") == 1


def test_chat_exits_without_sending_a_prompt() -> None:
    client = ScriptedClient([])
    for stop in ["exit", "/quit", "  Quit  ", EOFError, KeyboardInterrupt]:
        with (
            _temporary_project(),
            patch("builtins.input", side_effect=[stop]),
            patch("agent.__main__.build_model_client", return_value=client),
            redirect_stdout(io.StringIO()),
        ):
            assert main([]) == 0
    assert client.calls == []


def test_cli_streams_a_tool_call_and_sends_its_result() -> None:
    """Run an interactive chat with simulated input and HTTP responses."""

    class EventStream(io.BytesIO):
        headers = {"Content-Type": "text/event-stream"}

    def stream(*deltas: dict) -> EventStream:
        chunks = [json.dumps({"choices": [{"delta": delta}]}) for delta in deltas]
        data = "".join(f"data: {chunk}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
        return EventStream(data.encode())

    start = {"index": 0, "id": "c1", "function": {"name": "calc", "arguments": '{"expression":'}}
    finish = {"index": 0, "function": {"arguments": '"6 * 7"}'}}
    first = stream({"tool_calls": [start]}, {"tool_calls": [finish]})
    second = stream({"content": "The answer is "}, {"content": "42."})
    output = io.StringIO()
    with (
        _temporary_project(),
        patch.dict("os.environ", {}, clear=True),
        patch("sys.stdin", io.StringIO("What is 6 * 7?\n/exit\n")),
        patch("urllib.request.urlopen", side_effect=[first, second]) as send,
        redirect_stdout(output),
    ):
        assert main(["--provider", "openai", "--model", "demo"]) == 0

    assert send.call_count == 2
    request = json.loads(send.call_args_list[1].args[0].data)
    assert request["model"] == "demo"
    assert request["messages"][1] == {"role": "user", "content": "What is 6 * 7?"}
    call = request["messages"][-2]["tool_calls"][0]
    assert call["function"]["name"] == "calc"
    assert json.loads(call["function"]["arguments"]) == {"expression": "6 * 7"}
    assert request["messages"][-1] == {
        "role": "tool", "name": "calc", "tool_call_id": "c1", "content": "42",
    }
    assert output.getvalue().count("The answer is 42.") == 1
    assert output.getvalue().endswith("You> ")


def test_markdown_memory_preserves_handwritten_sections() -> None:
    with _temporary_project():
        path = Path("MEMORY.md")
        intro = "# Memory\n\nMy project notes."
        path.write_text(f"{intro}\n\n## Owner\nAda\n", encoding="utf-8")
        store = MemoryStore()
        assert store.read("Owner")[0].value == "Ada"

        # Edit another section during the session, then update the first one.
        with path.open("a", encoding="utf-8") as file:
            file.write("\n## Cities\n- 上海\n- London\n")
        store.write("Owner", "Frank")
        saved = path.read_text(encoding="utf-8")
        assert saved.startswith(f"{intro}\n\n## Owner\n[Open topic](memory/owner-")
        assert saved.endswith("## Cities\n- 上海\n- London\n")
        assert [v.value for v in store.versions("Owner")] == ["Ada", "Frank"]
        assert MemoryStore().read("Cities")[0].value == "- 上海\n- London"


def test_project_rules_require_approval_and_persist_separately() -> None:
    def propose(rule: str) -> AssistantTurn:
        return AssistantTurn(tool_calls=[
            ToolCall(id="p1", name="instructions_write", arguments={"content": rule}),
        ])

    writer = ScriptedClient([propose("- Use metric units."), AssistantTurn(content="Saved.")])
    editor = ScriptedClient([propose("- Use miles."), AssistantTurn(content="Unchanged.")])
    prompts = io.StringIO(
        "Add a project rule to use metric units.\ny\n/exit\n"
        "Change AGENTS.md to use miles.\nn\n/exit\n"
    )
    output = io.StringIO()
    with (
        _temporary_project(),
        patch("sys.stdin", prompts),
        patch("agent.__main__.build_model_client", side_effect=[writer, editor]),
        redirect_stdout(output),
    ):
        assert main([]) == 0
        assert "Use metric units." not in writer.calls[0]["messages"][0].content
        assert "Use metric units." in writer.calls[1]["messages"][0].content
        assert main([]) == 0
        assert "Use metric units." in editor.calls[0]["messages"][0].content
        assert "Use miles." not in editor.calls[1]["messages"][0].content
        assert Path("AGENTS.md").read_text(encoding="utf-8") == "- Use metric units.\n"
        assert not Path("MEMORY.md").exists()
    assert "Proposed AGENTS.md\n- Use miles." in output.getvalue()


def test_cli_memory_is_available_on_the_next_run() -> None:
    writer = ScriptedClient([
        AssistantTurn(tool_calls=[
            ToolCall(id="m1", name="memory_write", arguments={"key": "number", "value": "42"}),
        ]),
        AssistantTurn(content="Saved."),
    ])
    reader = ScriptedClient([AssistantTurn(tool_calls=[ToolCall("read", "memory_read", {"key": "number"})]),
                             AssistantTurn(content="Your number is 42.")])

    with (
        _temporary_project(),
        patch("sys.stdin", io.StringIO("Remember my number is 42.\n/exit\nWhat is my number?\n/exit\n")),
        patch("agent.__main__.build_model_client", side_effect=[writer, reader]),
        redirect_stdout(io.StringIO()),
    ):
        Path("AGENTS.override.md").write_text("Developer instructions for this project.", encoding="utf-8")
        assert main([]) == 0
        assert "Developer instructions" not in writer.calls[0]["messages"][0].content
        assert not Path("AGENTS.md").exists()
        assert "[Open topic](memory/number-" in Path("MEMORY.md").read_text(encoding="utf-8")
        assert MemoryStore().read("number")[0].value == "42"
        assert main([]) == 0

    messages = reader.calls[0]["messages"]
    assert "- number" in messages[0].content and "42" not in messages[0].content
    assert reader.calls[1]["messages"][-1].content == "number: 42"
    assert [m.role for m in messages] == ["system", "user"]


def test_child_memory_is_isolated_from_parent_file() -> None:
    def respond(messages: Sequence[Message], tools: Sequence[ToolSpec], model: str | None) -> AssistantTurn:
        last = messages[-1]
        if not any(tool.name == "subagent" for tool in tools):
            if last.role == "user":
                assert "## owner\nparent" not in (messages[0].content or "")
                return AssistantTurn(tool_calls=[
                    ToolCall(id="m1", name="memory_write", arguments={"key": "owner", "value": "child"}),
                ])
            assert "## owner\nchild" in (messages[0].content or "")
            return AssistantTurn(content="Child finished.")
        if last.role == "user":
            return AssistantTurn(tool_calls=[
                ToolCall(
                    id="s1",
                    name="subagent",
                    arguments={"prompt": "Write a note.", "description": "worker"},
                ),
                ToolCall(id="w1", name="subagent_wait", arguments={"name": "worker"}),
            ])
        return AssistantTurn(content=last.content or "")

    with TemporaryDirectory() as directory:
        path = Path(directory) / "MEMORY.md"
        MemoryStore(path=path).write("owner", "parent")
        answer = _run(ScriptedClient(respond), config=_config(memory_path=path))
        assert answer == "Child finished.", answer
        assert [note.value for note in MemoryStore(path=path).read("owner")] == ["parent"]


def test_final_answer_on_first_turn() -> None:
    answer = _run([AssistantTurn(content="hello")])
    assert answer == "hello"


class MessagesStream(io.BytesIO):
    """A Messages API reply made of successive streamed content blocks."""

    headers = {"Content-Type": "text/event-stream"}

    def __init__(self, *blocks: tuple[dict, list[dict]]) -> None:
        events = [{"type": "message_start"}]
        for i, (block, deltas) in enumerate(blocks):
            events.append({"type": "content_block_start", "index": i, "content_block": block})
            for delta in deltas:
                events.append({"type": "content_block_delta", "index": i, "delta": delta})
            events.append({"type": "content_block_stop", "index": i})
        events.append({"type": "message_stop"})
        super().__init__("".join(f"data: {json.dumps(e)}\n\n" for e in events).encode())


def test_metrics_merge_stream_snapshots_and_keep_reasoning_private() -> None:
    counts = {"input_tokens": 17, "cache_read_input_tokens": 25, "cache_creation_input_tokens": 3}
    events = [
        {"type": "message_start", "message": {"usage": {**counts, "output_tokens": 0}}},
        {"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "private"}},
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hello"}},
        {"type": "message_delta", "usage": {**counts, "output_tokens": 10},
         "timings": {"prompt_n": 20, "prompt_ms": 100, "prompt_per_second": 200,
                     "predicted_n": 10, "predicted_ms": 400, "predicted_per_second": 22.5}},
    ]
    stream = [f"data: {json.dumps(e)}".encode() for e in events]
    deltas = []
    turn = _read_turn(stream, deltas.append, 0, count_reasoning=lambda text: len(text))
    assert turn.content == "Hello" and "private" not in repr((turn, deltas))
    stats = summarize([turn.metrics])
    assert stats["prefillTokens"] == 20 and stats["cachedTokens"] == 25
    assert stats["inputTokens"] == 45 and stats["totalTokens"] == 55
    assert stats["reasoningTokens"] == 7 and stats["estimatedReasoning"]
    assert stats["decodeRate"] == 22.5 and not stats["estimatedDecode"]


def test_metrics_use_weighted_rates_and_distinguish_unknown_from_zero() -> None:
    one = measure({"input_tokens": 10, "output_tokens": 3, "reasoning_tokens": 0},
                  {}, started=1, first=1.25, last=1.5)
    two = measure({"input_tokens": 90, "output_tokens": 9, "cache_read_input_tokens": 5,
                   "output_tokens_details": {"reasoning_tokens": 4}},
                  {}, started=2, first=2.75, last=3)
    stats = summarize([one, two])
    assert stats["loops"] == 2 and stats["totalTokens"] == 117
    assert stats["prefillRate"] == 100 and stats["decodeRate"] == 24
    assert stats["estimatedPrefill"] and stats["estimatedDecode"]
    assert stats["reasoningTokens"] == 4 and stats["cachedTokens"] is None
    single = measure({"output_tokens": 2}, {}, started=0, first=1, last=1)
    assert single.decode_ms is None and single.decode_rate is None
    assert single.total_tokens is None and single.reasoning_tokens is None
    assert summarize([one, single])["decodeRate"] is None


def _gemini_stream(*events):
    return io.BytesIO("".join(f"data: {json.dumps(event)}\n\n" for event in events).encode())


def test_gemini_uses_windows_user_key_when_launcher_has_no_copy() -> None:
    registry = MagicMock()
    registry.QueryValueEx.return_value = ("saved-key", 1)
    with (
        patch.dict("os.environ", {"OPENAI_API_KEY": "tencent-only"}, clear=True),
        patch.dict(sys.modules, {"winreg": registry}),
        patch("agent.config.os.name", "nt"),
    ):
        config = _config(provider="gemini")
        assert config.api_key == "saved-key" and config.tokenhub_api_key == "tencent-only"
        registry.OpenKey.assert_called_once_with(registry.HKEY_CURRENT_USER, "Environment")
        assert registry.QueryValueEx.call_args.args[1] == "GEMINI_API_KEY"
        with patch.dict("os.environ", {"GEMINI_API_KEY": "explicit-key"}):
            config.select_model(GEMINI_CARBON)
            assert config.api_key == "explicit-key" and registry.OpenKey.call_count == 1
        registry.QueryValueEx.side_effect = FileNotFoundError
        config.select_model(GEMINI_CARBON)
        assert config.api_key == "" and config.tokenhub_api_key == "tencent-only"


def test_gemini_cli_streams_text_and_returns_signed_tool_calls() -> None:
    first = {"functionCall": {"name": "calc", "args": {"expression": "6*7"}, "id": "abc"},
             "thoughtSignature": "opaque-signature"}
    second = {"functionCall": {"name": "get_time", "args": {"timezone": "UTC"}}}
    calls = _gemini_stream({"candidates": [{"content": {"parts": [first, second]}}]})
    reply = _gemini_stream(
        {"candidates": [{"content": {"parts": [{"text": "Answer "}]}}]},
        {"candidates": [{"content": {"parts": [{"text": "42"}]}}]},
    )
    env = {"GEMINI_API_KEY": "google-only", "OPENAI_API_KEY": "tencent-only",
           "OPENAI_BASE_URL": "https://cloud.invalid/v1", "OPENAI_MODEL": "other"}
    with (
        _temporary_project(),
        patch.dict("os.environ", env, clear=True),
        patch("sys.stdin", io.StringIO("Multiply and check the time.\n/exit\n")),
        patch("urllib.request.urlopen", side_effect=[calls, reply]) as send,
        redirect_stdout(io.StringIO()) as output,
    ):
        assert main(["--provider", "gemini"]) == 0
    assert "Answer 42" in output.getvalue() and "opaque-signature" not in output.getvalue()
    assert send.call_count == 2
    for request_call in send.call_args_list:
        request = request_call.args[0]
        assert request.full_url == (
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-carbon:streamGenerateContent?alt=sse"
        )
        assert request.get_header("X-goog-api-key") == "google-only"
        assert request.get_header("X-api-key") is None and request.get_header("Authorization") is None
        assert b"google-only" not in request.data and b"tencent-only" not in request.data
    body = json.loads(request.data)
    assert "helpful agent" in body["systemInstruction"]["parts"][0]["text"]
    tools = body["tools"][0]["functionDeclarations"]
    assert {t["name"] for t in tools} == build_default_registry().names()
    assert all("parametersJsonSchema" in t for t in tools)
    prompt, assistant, results = body["contents"]
    assert prompt == {"role": "user", "parts": [{"text": "Multiply and check the time."}]}
    assert assistant["role"] == "model" and assistant["parts"][0] == first
    calc, time = results["parts"]
    assert calc["functionResponse"] == {"id": "abc", "name": "calc", "response": {"output": "42"}}
    assert time["functionResponse"]["id"] == assistant["parts"][1]["functionCall"]["id"]
    assert time["functionResponse"]["response"]["output"].endswith(" (UTC)")


def test_gemini_metrics_and_private_thoughts() -> None:
    stream = _gemini_stream(
        {"candidates": [{"content": {"parts": [{"thought": True, "text": "private"}, {"text": "Hi"}]}}],
         "usageMetadata": {"promptTokenCount": 90, "cachedContentTokenCount": 20, "candidatesTokenCount": 1}},
        {"candidates": [{"content": {"parts": [{"text": "!"}]}}]},
        {"usageMetadata": {"candidatesTokenCount": 2, "thoughtsTokenCount": 5, "totalTokenCount": 97}},
    )
    client = GeminiClient(base_url="https://example.invalid", default_model=GEMINI_CARBON,
                          api_key="fake", stream=lambda *_: stream)
    deltas = []
    turn = client.complete([Message("user", "hello")], [], on_delta=deltas.append)
    assert turn.content == "Hi!" and [d.text for d in deltas] == ["Hi", "!"]
    m = turn.metrics
    assert (m.prefill_tokens, m.input_tokens, m.cached_tokens) == (70, 90, 20)
    assert (m.output_tokens, m.decode_tokens, m.reasoning_tokens, m.total_tokens) == (7, 7, 5, 97)


def test_gemma_search_uses_curl_once_for_overlapping_stream_blocks() -> None:
    query = "上海 & Python #1"
    events = [
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking"}},
        {"type": "content_block_start", "index": 1,
         "content_block": {"type": "tool_use", "name": "web_search_bing", "id": "s1"}},
        {"type": "content_block_delta", "index": 1,
         "delta": {"type": "input_json_delta", "partial_json": json.dumps({"query": query})}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_stop", "index": 1},
    ]
    search = io.BytesIO("".join(f"data: {json.dumps(e)}\n\n" for e in events).encode())
    answer = MessagesStream(({"type": "text"}, [{"type": "text_delta", "text": "See https://python.org/"}]))
    rss = b"""<rss><channel><item><title>Python</title><link>https://python.org/</link>
              <description>Code &amp; docs</description></item></channel></rss>"""
    with (
        _temporary_project(),
        patch.dict("os.environ", {"OPENAI_API_KEY": "cloud-only", "OPENAI_BASE_URL": "https://cloud.invalid/v1",
                                 "OPENAI_MODEL": "cloud-default"}, clear=True),
        patch("sys.stdin", io.StringIO("Search the web.\n/exit\n")),
        patch("agent.web_search.subprocess.run") as curl,
        patch("urllib.request.urlopen", side_effect=[search, answer]) as send,
        redirect_stdout(io.StringIO()),
    ):
        curl.return_value = subprocess.CompletedProcess(["curl"], 0, rss, b"200")
        assert main(["--provider", "gemma"]) == 0

    curl.assert_called_once()
    command = curl.call_args.args[0]
    assert command[0] == "curl" and not curl.call_args.kwargs.get("shell")
    url = urlsplit(command[-1])
    assert (url.scheme, url.netloc, url.path) == ("https", "www.bing.com", "/search")
    assert parse_qs(url.query) == {"format": ["rss"], "q": [query]}
    assert send.call_count == 2
    request = send.call_args.args[0]
    assert request.full_url == GEMMA_BASE_URL + "/messages"
    assert request.get_header("X-api-key") is None
    body = json.loads(request.data)
    assert body["model"] == GEMMA_4
    tool, = [t for t in body["tools"] if t["name"] == "web_search_bing"]
    assert tool["input_schema"]["required"] == ["query"] and "type" not in tool
    result, = body["messages"][-1]["content"]
    assert result["tool_use_id"] == "s1" and "https://python.org/" in result["content"]
    assert "[Python](https://python.org/)\nCode & docs" in result["content"]


def test_bing_failures_are_specific_and_do_not_call_a_paid_tool() -> None:
    def response(xml, status=b"200", code=0):
        return subprocess.CompletedProcess(["curl"], code, xml, status)

    cases = [
        (FileNotFoundError(), "start curl"),
        (subprocess.TimeoutExpired("curl", 22), "timed out"),
        (response(b"", b"000", 28), "timed out"),
        (response(b"", b"private", 6), "curl error 6"),
        (response(b"private", b"429", 22), "HTTP 429"),
        (response(b"<broken"), "invalid XML"),
        (response(b"<html>private</html>"), "RSS feed"),
        (response(b"<rss><channel/></rss>"), "no results"),
    ]
    for outcome, expected in cases:
        client = ScriptedClient([
            AssistantTurn(tool_calls=[ToolCall("s1", "web_search_bing", {"query": "Shanghai"})]),
            AssistantTurn(content="Done"),
        ])
        with (
            _temporary_project(),
            patch("agent.web_search.subprocess.run", side_effect=[outcome]) as curl,
            patch("urllib.request.urlopen") as cloud,
        ):
            _run(client)
        cloud.assert_not_called()
        command = curl.call_args.args[0]
        assert "--fail" in command
        assert command[command.index("--retry") + 1] == "1"
        result = client.calls[-1]["messages"][-1].content
        assert expected in result and "private" not in result
        assert "Tell the user" not in result


def test_model_can_choose_another_search_after_bing_times_out() -> None:
    query = {"query": "Shanghai weather"}
    client = ScriptedClient([
        AssistantTurn(tool_calls=[ToolCall("b1", "web_search_bing", query)]),
        AssistantTurn(tool_calls=[ToolCall("d1", "web_search_deepseek", query)]),
        AssistantTurn(content="See the local report."),
    ])
    source = {"title": "Shanghai", "url": "https://example.org/weather", "snippet": "Local report"}
    reply = {"content": [{"type": "web_search_tool_result", "content": [source]}]}
    with (
        _temporary_project(),
        patch("agent.web_search.subprocess.run", side_effect=subprocess.TimeoutExpired("curl", 22)),
        patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(reply).encode())) as cloud,
    ):
        _run(client, config=_config(provider="gemma", tokenhub_api_key="test-key"))
    assert "timed out" in client.calls[1]["messages"][-1].content
    assert "[Shanghai](https://example.org/weather)" in client.calls[2]["messages"][-1].content
    cloud.assert_called_once()


def test_both_chats_can_choose_deepseek_search() -> None:
    link = "https://docs.python.org/3/tutorial/"
    server = "https://tokenhub.tencentmaas.com/v1/messages"
    for provider in ("gemma", "deepseek"):
        call = MessagesStream(({
            "type": "tool_use", "name": "web_search_deepseek", "id": "t1",
            "input": {"query": "Python tutorial"},
        }, []))
        result = io.BytesIO(json.dumps({"content": [
            {"type": "web_search_tool_result", "content": [
                {"title": "Python", "url": link, "snippet": "Learn Python", "encrypted_content": "hidden"},
            ]},
            {"type": "text", "text": "Unverified answer"},
        ]}).encode())
        reply = MessagesStream(({"type": "text"}, [{"type": "text_delta", "text": link}]))
        with (
            _temporary_project(),
            patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}, clear=True),
            patch("sys.stdin", io.StringIO("Find the tutorial. Private context stays here.\n/exit\n")),
            patch("urllib.request.urlopen", side_effect=[call, result, reply]) as send,
            redirect_stdout(io.StringIO()) as output,
        ):
            assert main(["--provider", provider]) == 0

        first, search, followup = [call.args[0] for call in send.call_args_list]
        assert first.full_url == followup.full_url == (GEMMA_BASE_URL + "/messages" if provider == "gemma" else server)
        assert first.get_header("X-api-key") == (None if provider == "gemma" else "test-key")
        tools = json.loads(first.data)["tools"]
        assert {tool["name"] for tool in tools} == build_default_registry().names()
        assert all("input_schema" in tool and "type" not in tool for tool in tools)
        assert search.full_url == server and search.get_header("X-api-key") == "test-key"
        body = json.loads(search.data)
        assert body["messages"] == [{"role": "user", "content": "Python tutorial"}]
        assert b"Private context" not in search.data
        assert body["tools"] == [{"type": "web_search_20250305", "name": "web_search", "max_uses": 10}]
        result, = json.loads(followup.data)["messages"][-1]["content"]
        assert result["tool_use_id"] == "t1" and link in result["content"]
        assert "hidden" not in result["content"] and "Unverified answer" not in result["content"]
        assert output.getvalue().count("[web_search_deepseek]") == 1


def test_deepseek_local_tool_results_share_one_user_message() -> None:
    first = MessagesStream(
        (
            {"type": "tool_use", "name": "calc", "id": "c1", "input": {}},
            [
                {"type": "input_json_delta", "partial_json": '{"expression":'},
                {"type": "input_json_delta", "partial_json": '"6*7"}'},
            ],
        ),
        ({"type": "tool_use", "name": "memory_read", "id": "m1", "input": {}}, []),
    )
    final = MessagesStream(({"type": "text"}, [{"type": "text_delta", "text": "42"}]))
    with (
        _temporary_project(),
        patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}, clear=True),
        patch("sys.stdin", io.StringIO("Calculate and read my notes.\n/exit\n")),
        patch("urllib.request.urlopen", side_effect=[first, final]) as send,
        redirect_stdout(io.StringIO()),
    ):
        assert main(["--provider", "deepseek"]) == 0

    assert send.call_count == 2
    body = json.loads(send.call_args.args[0].data)
    assistant, results = body["messages"][-2:]
    assert assistant["role"] == "assistant"
    assert assistant["content"][0]["input"] == {"expression": "6*7"}
    assert results["role"] == "user"
    assert results["content"] == [
        {"type": "tool_result", "tool_use_id": "c1", "content": "42"},
        {"type": "tool_result", "tool_use_id": "m1", "content": "No saved topics."},
    ]


# ---------------------------------------------------------------------------
# Runner (stdlib only — no pytest required)
# ---------------------------------------------------------------------------


def _run_all() -> int:
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    failed = 0
    for test in tests:
        try:
            test()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {test.__name__}: {type(exc).__name__}: {exc}")
        else:
            print(f"ok    {test.__name__}")
    print(f"{len(tests) - failed} passed, {failed} failed, {len(tests)} total")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(_run_all())
