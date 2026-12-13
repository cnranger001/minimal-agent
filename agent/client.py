"""Shared streaming helpers, the model interface and the Chat Completions client."""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict
from typing import Any, Protocol, runtime_checkable

from agent.types import AssistantTurn, Message, StreamDelta, ToolCall, ToolSpec

DeltaCallback = Callable[[StreamDelta], None]


def open_stream(request: urllib.request.Request, timeout: float):
    return urllib.request.urlopen(request, timeout=timeout)


@runtime_checkable
class ModelClient(Protocol):
    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        *,
        model: str | None = None,
        on_delta: DeltaCallback | None = None,
    ) -> AssistantTurn:
        """Report fragments to on_delta and return one complete turn."""
        ...


def _messages_to_openai(messages: Sequence[Message]) -> list[dict[str, Any]]:
    payload = []
    for msg in messages:
        item: dict[str, Any] = {"role": msg.role, "content": msg.content}
        if msg.tool_calls:
            item["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments),
                    },
                }
                for call in msg.tool_calls
            ]
        if msg.role == "tool":
            item["tool_call_id"] = msg.tool_call_id
            item["name"] = msg.name
        payload.append(item)
    return payload


class OpenAICompatClient:
    """Send a Chat Completions request and assemble the model's response."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        default_model: str,
        timeout: float = 60.0,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.timeout = timeout

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        *,
        model: str | None = None,
        on_delta: DeltaCallback | None = None,
    ) -> AssistantTurn:
        body: dict[str, Any] = {
            "model": model or self.default_model,
            "messages": _messages_to_openai(messages),
            "stream": True,
        }
        if tools:
            body["tools"] = [{"type": "function", "function": asdict(tool)} for tool in tools]

        request = urllib.request.Request(
            url=f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            },
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return _read_chat_stream(response, on_delta)


def iter_sse(response: Any) -> Iterator[dict[str, Any]]:
    """Read the JSON data events shared by both streaming APIs."""
    for line in response:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        yield json.loads(data)


def _iter_deltas(response: Any) -> Iterator[dict[str, Any]]:
    """A JSON reply is one complete message. A stream delivers it in pieces."""
    if "json" in response.headers.get("Content-Type", ""):
        yield json.load(response)["choices"][0]["message"]
        return

    for event in iter_sse(response):
        for choice in event["choices"]:
            yield choice["delta"]


def _read_chat_stream(response: Any, on_delta: DeltaCallback | None) -> AssistantTurn:
    text_parts = []
    calls: dict[int, dict[str, str]] = {}

    for delta in _iter_deltas(response):
        text = delta.get("content")
        if text:
            text_parts.append(text)
            if on_delta:
                on_delta(StreamDelta(text=text))

        # Streamed calls carry their index. A complete reply uses list order.
        for position, part in enumerate(delta.get("tool_calls") or []):
            index = part.get("index", position)
            call = calls.setdefault(index, {"arguments": ""})
            fn = part["function"]
            if part.get("id"):
                call["id"] = part["id"]
            if fn.get("name"):
                call["name"] = fn["name"]
            call["arguments"] += fn.get("arguments") or ""
            if on_delta:
                on_delta(
                    StreamDelta(
                        tool_call_index=index,
                        tool_call_id=call.get("id"),
                        tool_name=fn.get("name"),
                        arguments_chunk=fn.get("arguments"),
                    )
                )

    # Only parse the arguments after all fragments have arrived.
    tool_calls = [
        ToolCall(id=call["id"], name=call["name"], arguments=json.loads(call["arguments"]))
        for _, call in sorted(calls.items())
    ]
    return AssistantTurn(content="".join(text_parts), tool_calls=tool_calls)
