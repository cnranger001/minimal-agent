"""Optional callbacks around the loop.

Hooks are the preferred extension point for logging, metrics, UI streaming,
tracing, or policy. Implement only the methods you care about; HookList
skips the rest. Do not put control-flow in a hook — the loop still decides
when to call tools and when to stop.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from agent.types import AssistantTurn, Message, StreamDelta, ToolCall


@runtime_checkable
class Hook(Protocol):
    """Structural protocol: any object with some of these methods works."""

    def before_turn(
        self,
        *,
        messages: list[Message],
        turn_index: int,
        depth: int,
        name: str,
    ) -> None: ...

    def after_turn(self, *, turn: AssistantTurn, turn_index: int, depth: int, name: str) -> None: ...

    def before_tool(self, *, call: ToolCall, depth: int, name: str) -> None: ...

    def after_tool(self, *, call: ToolCall, result: str, depth: int, name: str) -> None: ...

    def on_delta(self, delta: StreamDelta, *, depth: int, name: str) -> None: ...

    def on_agent_start(self, *, goal: str, depth: int, name: str) -> None: ...

    def on_agent_end(self, *, answer: str, depth: int, name: str) -> None: ...


def _call(obj: Any, method: str, *args: Any, **kwargs: Any) -> None:
    fn = getattr(obj, method, None)
    if callable(fn):
        fn(*args, **kwargs)


class HookList:
    """Fan-out to many hooks. Add features with `hooks.add(...)` — don't edit the loop."""

    def __init__(self, hooks: list[Any] | None = None) -> None:
        self._hooks: list[Any] = list(hooks or [])

    def add(self, hook: Any) -> None:
        self._hooks.append(hook)

    def before_turn(self, **kwargs: Any) -> None:
        for hook in self._hooks:
            _call(hook, "before_turn", **kwargs)

    def after_turn(self, **kwargs: Any) -> None:
        for hook in self._hooks:
            _call(hook, "after_turn", **kwargs)

    def before_tool(self, **kwargs: Any) -> None:
        for hook in self._hooks:
            _call(hook, "before_tool", **kwargs)

    def after_tool(self, **kwargs: Any) -> None:
        for hook in self._hooks:
            _call(hook, "after_tool", **kwargs)

    def on_delta(self, delta: StreamDelta, **kwargs: Any) -> None:
        for hook in self._hooks:
            _call(hook, "on_delta", delta, **kwargs)

    def on_agent_start(self, **kwargs: Any) -> None:
        for hook in self._hooks:
            _call(hook, "on_agent_start", **kwargs)

    def on_agent_end(self, **kwargs: Any) -> None:
        for hook in self._hooks:
            _call(hook, "on_agent_end", **kwargs)


class ChatHook:
    """Stream the parent's reply and show the tools it calls."""

    def on_agent_start(self, *, depth: int, **kwargs: Any) -> None:
        if depth == 0:
            self.streamed = False
            print("Agent> ", end="", flush=True)

    def after_tool(self, *, call: ToolCall, result: str, depth: int, **kwargs: Any) -> None:
        if depth == 0 and call.name == "export_file" and getattr(result, "artifact", None):
            import json
            location = json.loads(result).get("location")
            if location:
                print(location, flush=True)

    def on_delta(self, delta: StreamDelta, *, depth: int, **kwargs: Any) -> None:
        if depth == 0 and delta.text:
            print(delta.text, end="", flush=True)
            self.streamed = True
        elif depth == 0 and delta.tool_name:
            prefix = "\n" if self.streamed else ""
            print(f"{prefix}[{delta.tool_name}] ", end="", flush=True)
            self.streamed = False

    def on_agent_end(self, *, answer: str, depth: int, **kwargs: Any) -> None:
        if depth == 0:
            print("" if self.streamed else answer)


class PrintHook:
    """Optional trace of agent runs and tool results for Python callers."""

    def __init__(self, stream: Any | None = None) -> None:
        import sys

        self._stream = stream or sys.stdout
        self._prefix_printed = False

    def on_agent_start(self, *, goal: str, depth: int, name: str) -> None:
        indent = "  " * depth
        self._stream.write(f"{indent}[{name} d{depth}] start: {goal}\n")
        self._stream.flush()

    def on_delta(self, delta: StreamDelta, *, depth: int, name: str) -> None:
        if delta.text:
            self._stream.write(delta.text)
            self._stream.flush()
        elif delta.tool_name:
            indent = "  " * depth
            self._stream.write(f"\n{indent}[{name}] tool → {delta.tool_name}\n")
            self._stream.flush()

    def after_tool(self, *, call: ToolCall, result: str, depth: int, name: str) -> None:
        indent = "  " * depth
        preview = result if len(result) < 200 else result[:197] + "..."
        self._stream.write(f"{indent}[{name}] {call.name} => {preview}\n")
        self._stream.flush()

    def on_agent_end(self, *, answer: str, depth: int, name: str) -> None:
        indent = "  " * depth
        self._stream.write(f"\n{indent}[{name} d{depth}] done.\n")
        self._stream.flush()
