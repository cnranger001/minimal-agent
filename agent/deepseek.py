"""Stream the Messages API shared by local llama-server and Tencent TokenHub."""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

from agent.client import DeltaCallback, iter_sse, open_stream
from agent.metrics import measure
from agent.types import AssistantTurn, Message, StreamDelta, ToolCall, ToolSpec


@dataclass(kw_only=True)
class MessagesClient:
    base_url: str
    default_model: str
    api_key: str = field(default="", repr=False)
    timeout: float = 60.0
    # The ACP server supplies a cancellable stream. The CLI uses urllib.
    stream: Callable = open_stream
    count_reasoning: Callable[[str], int | None] | None = None

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        *,
        model: str | None = None,
        on_delta: DeltaCallback | None = None,
    ) -> AssistantTurn:
        system, conversation = _messages(messages)
        definitions: list[dict[str, Any]] = [
            {"name": t.name, "description": t.description, "input_schema": t.parameters}
            for t in tools
        ]
        body = {
            "model": model or self.default_model,
            "system": system,
            "messages": conversation,
            "max_tokens": 4096,
            "thinking": {"type": "disabled"},
            "stream": True,
        }
        if definitions:
            body["tools"] = definitions
        request = urllib.request.Request(
            url=f"{self.base_url.rstrip('/')}/messages",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            },
        )
        if self.api_key:
            request.add_header("x-api-key", self.api_key)
        started = perf_counter()
        with self.stream(request, self.timeout) as response:
            return _read_turn(response, on_delta, started, self.count_reasoning)


# Preserve the original public import. Both models speak the same Messages API.
DeepSeekClient = MessagesClient


def _messages(messages: Sequence[Message]) -> tuple[str, list[dict[str, Any]]]:
    """The Messages API groups results from the same turn in one user message."""
    system = ""
    conversation: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role == "system":
            system = msg.content or ""
        elif msg.role == "tool":
            if conversation[-1]["role"] != "user":
                conversation.append({"role": "user", "content": []})
            conversation[-1]["content"].append(
                {"type": "tool_result", "tool_use_id": msg.tool_call_id, "content": msg.content}
            )
        elif msg.tool_calls:
            blocks: list[dict[str, Any]] = []
            if msg.content:
                blocks.append({"type": "text", "text": msg.content})
            for call in msg.tool_calls:
                blocks.append(
                    {"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments}
                )
            conversation.append({"role": "assistant", "content": blocks})
        else:
            conversation.append({"role": msg.role, "content": msg.content})
    return system, conversation


def _read_turn(response: Any, on_delta: DeltaCallback | None, started: float, count_reasoning=None) -> AssistantTurn:
    """Display tool activity and send local calls to the agent loop."""
    turn = AssistantTurn()
    usage, timings = {}, {}
    first = last = None
    thinking = []
    # llama-server can start a tool before it closes an earlier thinking block.
    tools = {}
    arguments = {}
    for event in iter_sse(response):
        kind = event["type"]
        index = event.get("index")
        # Usage snapshots are cumulative within a single streamed request.
        if kind == "message_start":
            usage.update(event.get("message", {}).get("usage") or {})
            # The initial output count precedes generation, so it is not a final count.
            usage.pop("output_tokens", None)
        usage.update(event.get("usage") or {})
        timings.update(event.get("timings") or {})
        delta = event.get("delta", {})
        block_start = event.get("content_block", {})
        has_delta = kind == "content_block_delta" and any(
            delta.get(k) for k in ("text", "thinking", "partial_json")
        )
        if has_delta or block_start.get("type") == "tool_use":
            last = perf_counter()
            if first is None:
                first = last
            if count_reasoning and delta.get("thinking"):
                thinking.append(delta["thinking"])
        if kind == "content_block_start":
            block = event["content_block"]
            if block["type"] == "tool_use":
                tools[index] = block
                arguments[index] = ""
            if block["type"] == "tool_use" and on_delta:
                on_delta(StreamDelta(
                    tool_call_index=index,
                    tool_call_id=block["id"],
                    tool_name=block["name"],
                ))
            if block["type"] == "text" and turn.content:
                turn.content += "\n\n"
                if on_delta:
                    on_delta(StreamDelta(text="\n\n"))
        elif kind == "content_block_delta":
            if delta["type"] == "text_delta":
                turn.content += delta["text"]
                if on_delta:
                    on_delta(StreamDelta(text=delta["text"]))
            elif delta["type"] == "input_json_delta" and index in tools:
                arguments[index] += delta["partial_json"]
                if on_delta:
                    on_delta(StreamDelta(
                        tool_call_index=index,
                        tool_call_id=tools[index]["id"],
                        arguments_chunk=delta["partial_json"],
                    ))
        elif kind == "content_block_stop" and index in tools:
            block = tools.pop(index)
            data = arguments.pop(index)
            turn.tool_calls.append(ToolCall(
                id=block["id"],
                name=block["name"],
                arguments=json.loads(data) if data else block.get("input", {}),
            ))
    turn.metrics = measure(usage, timings, started, first, last)
    if thinking and turn.metrics.reasoning_tokens is None:
        turn.metrics.reasoning_tokens = count_reasoning("".join(thinking))
        turn.metrics.estimated_reasoning = turn.metrics.reasoning_tokens is not None
    return turn
