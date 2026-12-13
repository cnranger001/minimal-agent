"""One independent, tool-free extraction request. Never include the assistant transcript."""

import json
from copy import copy
from urllib.error import HTTPError, URLError

from agent.client import ModelClient, open_stream
from agent.config import AgentConfig
from agent.factory import build_model_client
from agent.memory_prompts import EXTRACT
from agent.memory_trace import Trace
from agent.types import Message


class MemoryExtractor:
    def __init__(self, config: AgentConfig, client: ModelClient):
        # Snapshot the model before the user can switch chats or providers.
        self.model = config.model
        if config.memory_model in ("same", "manual", config.model):
            self.client = copy(client)
            # The reply's cancellable stream belongs to a different lifetime.
            if hasattr(self.client, "stream"):
                self.client.stream = open_stream
                if hasattr(self.client, "count_reasoning"):
                    self.client.count_reasoning = None
        else:
            settings = copy(config)
            settings.select_model(config.memory_model)
            self.model = settings.model
            self.client = build_model_client(settings)

    def extract(self, text: str, keys: list[str], trace: Trace) -> list[dict]:
        data = {"message": text, "existing_keys": keys}
        end = trace.start("MemoryExtractor.extract", {
            "model": self.model, "user": data, "tools": [], "system": EXTRACT,
        })
        try:
            turn = self.client.complete(
                [Message("system", EXTRACT), Message("user", json.dumps(data, ensure_ascii=False))],
                [], model=self.model,
            )
            raw = turn.content.strip()
            if raw.startswith("```"):
                raw = raw.partition("\n")[2].removesuffix("```").strip()
            candidates = json.loads(raw)
            if not isinstance(candidates, list) or not all(isinstance(item, dict) for item in candidates):
                raise ValueError("Expected an array of facts")
        except Exception as exc:
            # Never expose an HTTP body, credentials or unparsed model text in the trace.
            message = "The extractor did not return a JSON array of facts."
            if isinstance(exc, HTTPError):
                message = f"The extractor returned HTTP {exc.code}."
            elif isinstance(exc, (URLError, TimeoutError)):
                message = "Could not reach the selected extractor."
            end({"error": type(exc).__name__, "message": message}, "failed")
            raise
        end({"candidates": candidates, "inputTokens": turn.metrics.input_tokens,
             "outputTokens": turn.metrics.output_tokens})
        return candidates
