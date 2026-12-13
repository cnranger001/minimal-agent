"""Translate the shared chat and tools to Google's streaming Gemini REST API."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from time import perf_counter
from urllib.parse import quote
from urllib.request import Request
from uuid import uuid4

from agent.client import DeltaCallback, iter_sse, open_stream
from agent.metrics import measure
from agent.types import AssistantTurn, Message, StreamDelta, ToolCall, ToolSpec


@dataclass(kw_only=True)
class GeminiClient:
    base_url: str
    default_model: str
    api_key: str = field(repr=False)
    timeout: float = 60.0
    stream: Callable = open_stream

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        *,
        model: str | None = None,
        on_delta: DeltaCallback | None = None,
    ) -> AssistantTurn:
        body = _messages(messages)
        if tools:
            body["tools"] = [{"functionDeclarations": [
                {"name": t.name, "description": t.description, "parametersJsonSchema": t.parameters}
                for t in tools
            ]}]
        name = quote(model or self.default_model, safe="")
        request = Request(
            f"{self.base_url}/models/{name}:streamGenerateContent?alt=sse",
            data=json.dumps(body).encode(),
            headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json",
                     "Accept": "text/event-stream"},
        )
        started = perf_counter()
        with self.stream(request, self.timeout) as response:
            return _read_turn(response, on_delta, started)


def _messages(messages: Sequence[Message]) -> dict:
    """Pair each model function call with its result, grouping parallel results."""
    contents = []
    body = {"contents": contents}
    for msg in messages:
        if msg.role == "system":
            body["systemInstruction"] = {"parts": [{"text": msg.content}]}
        elif msg.role == "tool":
            if contents[-1]["role"] != "user":
                contents.append({"role": "user", "parts": []})
            contents[-1]["parts"].append({"functionResponse": {
                "name": msg.name, "id": msg.tool_call_id, "response": {"output": msg.content},
            }})
        elif msg.role == "assistant":
            parts = [{"text": msg.content}] if msg.content else []
            for call in msg.tool_calls or []:
                part = {"functionCall": {"name": call.name, "id": call.id, "args": call.arguments}}
                if call.signature:
                    part["thoughtSignature"] = call.signature
                parts.append(part)
            contents.append({"role": "model", "parts": parts})
        else:
            contents.append({"role": "user", "parts": [{"text": msg.content}]})
    return body


def _read_turn(response, on_delta: DeltaCallback | None, started: float) -> AssistantTurn:
    turn = AssistantTurn()
    usage = {}
    first = last = None
    for event in iter_sse(response):
        usage.update(event.get("usageMetadata", {}))
        for candidate in event.get("candidates", []):
            for part in candidate.get("content", {}).get("parts", []):
                if part.get("thought"):
                    continue
                if "functionCall" in part:
                    fn = part["functionCall"]
                    call = ToolCall(fn.get("id") or uuid4().hex, fn["name"], fn.get("args", {}),
                                    signature=part.get("thoughtSignature"))
                    delta = StreamDelta(tool_call_index=len(turn.tool_calls),
                                        tool_call_id=call.id, tool_name=call.name)
                    turn.tool_calls.append(call)
                elif part.get("text"):
                    turn.content += part["text"]
                    delta = StreamDelta(text=part["text"])
                else:
                    continue
                last = perf_counter()
                if first is None:
                    first = last
                if on_delta:
                    on_delta(delta)

    # Google's prompt total already includes cached tokens. Its candidate count
    # excludes reasoning, which the GUI includes in output.
    counts = {}
    if "promptTokenCount" in usage:
        cached = usage.get("cachedContentTokenCount", 0)
        counts["input_tokens"] = usage["promptTokenCount"] - cached
        counts["cache_read_input_tokens"] = cached
    if "candidatesTokenCount" in usage:
        counts["output_tokens"] = usage["candidatesTokenCount"] + usage.get("thoughtsTokenCount", 0)
    if "thoughtsTokenCount" in usage:
        counts["reasoning_tokens"] = usage["thoughtsTokenCount"]
    if "totalTokenCount" in usage:
        counts["total_tokens"] = usage["totalTokenCount"]
    turn.metrics = measure(counts, {}, started, first, last)
    return turn
