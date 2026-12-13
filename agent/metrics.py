"""Timing and token accounting for the model calls behind one reply."""

from dataclasses import dataclass


@dataclass
class TurnMetrics:
    prefill_tokens: int | None = None
    prefill_ms: float | None = None
    prefill_rate: float | None = None
    decode_tokens: int | None = None
    decode_ms: float | None = None
    decode_rate: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int | None = None
    reasoning_tokens: int | None = None
    total_tokens: int | None = None
    estimated_prefill: bool = False
    estimated_decode: bool = False
    estimated_reasoning: bool = False


def rate(tokens, milliseconds):
    if tokens is not None and milliseconds and milliseconds > 0:
        return 1000 * tokens / milliseconds


def measure(usage, timings, started, first, last) -> TurnMetrics:
    """Prefer server timings. Otherwise measure delivery of the streamed output."""
    cached = usage.get("cache_read_input_tokens", timings.get("cache_n"))
    uncached = usage.get("input_tokens")
    prefill = timings.get("prompt_n")
    if uncached is not None:
        uncached += usage.get("cache_creation_input_tokens", 0)
        if prefill is None:
            prefill = uncached
    else:
        uncached = prefill
    inputs = uncached + (cached or 0) if uncached is not None else None
    outputs = usage.get("output_tokens", timings.get("predicted_n"))
    decoded = timings.get("predicted_n", outputs)
    total = inputs + outputs if inputs is not None and outputs is not None else None
    details = usage.get("output_tokens_details") or usage.get("completion_tokens_details") or {}
    reasoning = usage.get("reasoning_tokens", details.get("reasoning_tokens", usage.get("thinking_tokens")))

    prefill_ms = timings.get("prompt_ms")
    decode_ms = timings.get("predicted_ms")
    estimated_prefill = prefill_ms is None and first is not None
    estimated_decode = decode_ms is None and first is not None and last is not None and last > first
    if estimated_prefill:
        prefill_ms = (first - started) * 1000
    if estimated_decode:
        decode_ms = (last - first) * 1000

    return TurnMetrics(
        prefill_tokens=prefill, prefill_ms=prefill_ms,
        prefill_rate=timings.get("prompt_per_second") or rate(prefill, prefill_ms),
        decode_tokens=decoded, decode_ms=decode_ms,
        decode_rate=timings.get("predicted_per_second") or rate(decoded, decode_ms),
        input_tokens=inputs, output_tokens=outputs, cached_tokens=cached,
        reasoning_tokens=reasoning, total_tokens=usage.get("total_tokens", total),
        estimated_prefill=estimated_prefill, estimated_decode=estimated_decode,
    )


def summarize(turns: list[TurnMetrics]) -> dict:
    """Each completed parent model call is one loop. Never add partial counts."""
    def total(field):
        values = [getattr(turn, field) for turn in turns]
        return sum(values) if values and None not in values else None

    def speed(phase):
        if len(turns) == 1:
            return getattr(turns[0], phase + "_rate")
        return rate(total(phase + "_tokens"), total(phase + "_ms"))

    return {
        "loops": len(turns),
        "prefillTokens": total("prefill_tokens"), "prefillMs": total("prefill_ms"),
        "prefillRate": speed("prefill"),
        "decodeTokens": total("decode_tokens"), "decodeMs": total("decode_ms"),
        "decodeRate": speed("decode"),
        "inputTokens": total("input_tokens"), "outputTokens": total("output_tokens"),
        "cachedTokens": total("cached_tokens"), "reasoningTokens": total("reasoning_tokens"),
        "totalTokens": total("total_tokens"),
        "estimatedPrefill": any(t.estimated_prefill for t in turns),
        "estimatedDecode": any(t.estimated_decode for t in turns),
        "estimatedReasoning": any(t.estimated_reasoning for t in turns),
    }
