"""Test-only model double. Not part of the agent package."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from typing import Any

from agent.client import DeltaCallback
from agent.types import AssistantTurn, Message, StreamDelta, ToolSpec


class ScriptedClient:
    """Deterministic stand-in for unit tests. No network.

    Pass either a list of turns (consumed in order, thread-safe) or a
    callable `responder(messages, tools, model) -> AssistantTurn`.
    Deltas are synthesized from the finished turn so the streaming hook
    still fires.
    """

    def __init__(
        self,
        script: list[AssistantTurn] | Callable[..., AssistantTurn],
    ) -> None:
        self._script = script if callable(script) else iter(script)
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        *,
        model: str | None = None,
        on_delta: DeltaCallback | None = None,
    ) -> AssistantTurn:
        # Record the call under the lock, but invoke a callable responder
        # *outside* it. A child may block in its responder (or just run in
        # parallel with the parent); holding the lock would stall the parent.
        with self._lock:
            self.calls.append(
                {
                    "messages": list(messages),
                    "tools": list(tools),
                    "model": model,
                }
            )
        if callable(self._script):
            turn = self._script(messages, tools, model)
        else:
            with self._lock:
                turn = next(self._script)

        if on_delta:
            if turn.content:
                on_delta(StreamDelta(text=turn.content))
            for i, call in enumerate(turn.tool_calls):
                on_delta(StreamDelta(tool_call_index=i, tool_call_id=call.id, tool_name=call.name))
        return turn
