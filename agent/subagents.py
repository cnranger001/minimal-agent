"""Start a child in a background thread and wait for its answer by name."""

from __future__ import annotations

import re
import threading
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import replace
from typing import TYPE_CHECKING

from agent.tools import ToolContext, ToolRegistry

if TYPE_CHECKING:
    from agent.client import ModelClient
    from agent.config import AgentConfig
    from agent.hooks import HookList


# The loop hides both tools at the depth limit.
SUBAGENT_TOOL_NAMES = ("subagent", "subagent_wait")


class SubagentManager:
    def __init__(
        self,
        *,
        run_fn: Callable[..., str],
        client: ModelClient,
        config: AgentConfig,
        registry: ToolRegistry,
        hooks: HookList,
        parent_depth: int,
    ) -> None:
        self._run_fn = run_fn
        self.client = client
        self._config = config
        self._registry = registry
        self.hooks = hooks
        self._parent_depth = parent_depth
        self._lock = threading.Lock()
        self._children: dict[str, Future[str]] = {}

    def start(
        self,
        prompt: str,
        description: str,
        name: str | None = None,
        model: str | None = None,
    ) -> str:
        """Start a child and immediately return its name."""
        with self._lock:
            running = sum(not child.done() for child in self._children.values())
            limit = self._config.max_active_subagents
            if running >= limit:
                return f"error: already {running} active subagents; cap is {limit}"
            child_name = self._allocate_name(name or description)
            future: Future[str] = Future()
            self._children[child_name] = future

        # Run the same loop with a fresh memory store and plan.
        config = replace(self._config, model=model or self._config.model, memory_path=None)
        client = self.client  # Keep the provider this child started with.

        def run_child() -> None:
            try:
                answer = self._run_fn(
                    prompt,
                    config=config,
                    client=client,
                    registry=self._registry,
                    hooks=self.hooks,
                    depth=self._parent_depth + 1,
                    name=child_name,
                )
                future.set_result(answer)
            except Exception as exc:
                # Transfer the exception to the parent waiting on this thread.
                future.set_exception(exc)

        threading.Thread(target=run_child, name=f"subagent-{child_name}", daemon=True).start()
        return child_name

    def wait(self, name: str, timeout: float | None = None) -> str:
        """Block until the named child returns its answer."""
        limit = self._config.subagent_wait_timeout if timeout is None else timeout
        return self._children[name].result(timeout=limit)

    def _allocate_name(self, hint: str) -> str:
        number = len(self._children) + 1
        name = _slug(hint) or f"child-{number}"
        while name in self._children:
            name = f"{name}-{number}"
        return name


def _slug(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return text[:32]


def register_subagent_tools(registry: ToolRegistry) -> None:
    registry.register(
        name="subagent",
        description=(
            "Start a child agent with the same loop as yours. Returns the child's "
            "name immediately; it does not wait for the child's answer. "
            "Call subagent_wait later if you need the final text before continuing."
        ),
        parameters={
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "The child's goal / instructions."},
                "description": {
                    "type": "string",
                    "description": "Short label used to name the child, e.g. 'unit-tests'.",
                },
                "name": {"type": "string", "description": "Optional explicit child name."},
                "model": {
                    "type": "string",
                    "description": "Optional model override. Defaults to the parent's model.",
                },
            },
            "required": ["prompt", "description"],
            "additionalProperties": False,
        },
        handler=_subagent_start,
    )
    registry.register(
        name="subagent_wait",
        description=(
            "Block until a child started with subagent finishes, and return its "
            "final text. Use this when you cannot continue without that result."
        ),
        parameters={
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Name returned by subagent."},
                "timeout": {
                    "type": "number",
                    "description": "Seconds to wait. Defaults to the agent's subagent_wait_timeout.",
                },
            },
            "required": ["name"],
            "additionalProperties": False,
        },
        handler=_subagent_wait,
    )


def _subagent_start(
    ctx: ToolContext,
    prompt: str,
    description: str,
    name: str | None = None,
    model: str | None = None,
) -> str:
    return ctx.subagents.start(prompt, description, name=name, model=model)


def _subagent_wait(ctx: ToolContext, name: str, timeout: float | None = None) -> str:
    return ctx.subagents.wait(name, timeout=timeout)
