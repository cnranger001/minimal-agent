"""Shared types for the agent loop, model client, and tools.

These are deliberately small and boring. New features should reuse them
rather than inventing parallel message or tool-call shapes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from agent.metrics import TurnMetrics

Role = Literal["system", "user", "assistant", "tool"]


@dataclass
class ToolCall:
    """A completed tool call requested by the model.

    `arguments` is already-parsed JSON (a dict). The loop never executes a
    tool from a partial/streaming argument string — only from this object,
    and only after the model turn has finished.
    """

    id: str
    name: str
    arguments: dict[str, Any]
    # Gemini requires an opaque signature on the corresponding function call.
    signature: str | None = field(default=None, repr=False)


@dataclass
class Message:
    """One entry in the conversation the model sees.

    - assistant messages may carry `tool_calls`
    - tool messages carry `tool_call_id` (and usually `name`) plus the result text
    """

    role: Role
    content: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None
    name: str | None = None


@dataclass
class ToolSpec:
    """JSON-Schema description of a tool, sent to the model.

    Handlers live in the registry, not here. The model client should only
    need `name`, `description`, and `parameters`.
    """

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class AssistantTurn:
    """A finished model turn: optional text plus zero or more tool calls.

    The loop treats an empty `tool_calls` list as a final answer and stops.
    """

    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    metrics: TurnMetrics = field(default_factory=TurnMetrics)


@dataclass
class StreamDelta:
    """A partial observation from the model client.

    Streaming is *not* a second control path. The loop must ignore these
    for decisions and only act on the completed `AssistantTurn`. Hooks may
    print or log deltas so a human can watch the model think.
    """

    text: str | None = None
    tool_call_index: int | None = None
    tool_call_id: str | None = None
    tool_name: str | None = None
    arguments_chunk: str | None = None
