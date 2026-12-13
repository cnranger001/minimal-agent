"""Tool registry and the per-run context handed to every handler.

Add a new tool by registering it on a ToolRegistry (decorator or
`register()`). Do not add a special case inside the agent loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

from agent.types import ToolSpec

if TYPE_CHECKING:
    from agent.config import AgentConfig
    from agent.memory import MemoryStore
    from agent.planning import TodoList
    from agent.subagents import SubagentManager


# A handler receives the run's ToolContext plus the model's parsed arguments.
# Its return value becomes the tool result in the next model turn.
ToolHandler = Callable[..., str]


@dataclass
class ToolContext:
    """State a tool is allowed to touch.

    This is the seam for later features: put new shared state here (a
    filesystem sandbox, a budget counter, …) instead of using globals.
    """

    config: AgentConfig
    memory: MemoryStore
    todos: TodoList
    subagents: SubagentManager
    depth: int
    name: str
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolEntry:
    spec: ToolSpec
    handler: ToolHandler


class ToolRegistry:
    """Named collection of tools. Registries are cheap to copy and filter.

    The loop asks for `specs()` to send to the model, then `call()` to run
    a handler. Child agents usually share the same registry; the loop
    hides subagent tools when the depth cap would be exceeded.
    """

    def __init__(self) -> None:
        self._tools: dict[str, ToolEntry] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: ToolHandler,
    ) -> None:
        self._tools[name] = ToolEntry(
            spec=ToolSpec(name=name, description=description, parameters=parameters),
            handler=handler,
        )

    def tool(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any] | None = None,
    ) -> Callable[[ToolHandler], ToolHandler]:
        """Decorator form: `@registry.tool("echo", "Echo text", {...})`."""

        params = parameters or {"type": "object", "properties": {}}

        def decorator(fn: ToolHandler) -> ToolHandler:
            self.register(name, description, params, fn)
            return fn

        return decorator

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def copy(self) -> ToolRegistry:
        clone = ToolRegistry()
        clone._tools = dict(self._tools)
        return clone

    def without(self, *names: str) -> ToolRegistry:
        """Return a registry with some tools removed (used for the depth cap)."""

        clone = self.copy()
        for name in names:
            clone.unregister(name)
        return clone

    def get(self, name: str) -> ToolEntry | None:
        return self._tools.get(name)

    def specs(self) -> list[ToolSpec]:
        return [entry.spec for entry in self._tools.values()]

    def names(self) -> set[str]:
        return set(self._tools)

    def call(self, ctx: ToolContext, name: str, arguments: dict[str, Any]) -> str:
        return self._tools[name].handler(ctx, **arguments)
