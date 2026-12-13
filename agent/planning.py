"""Flat planning list. No ids, no priorities, no dependency graph.

`todo_write` *replaces* the whole list each time, matching the design of
a simple checklist the model can rewrite as it works. The current list is
shown in the system context every turn.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from agent.tools import ToolContext, ToolRegistry

TodoStatus = Literal["pending", "in_progress", "completed"]

_STATUS_MARK = {
    "pending": "[ ]",
    "in_progress": "[~]",
    "completed": "[x]",
}


@dataclass
class Todo:
    content: str
    status: TodoStatus


@dataclass
class TodoList:
    items: list[Todo] = field(default_factory=list)

    def replace(self, items: list[Todo]) -> None:
        self.items = list(items)

    def as_prompt_block(self) -> str:
        if not self.items:
            return ""
        lines = ["## Plan"]
        for todo in self.items:
            mark = _STATUS_MARK[todo.status]
            lines.append(f"- {mark} {todo.content} ({todo.status})")
        return "\n".join(lines)


def register_planning_tools(registry: ToolRegistry) -> None:
    registry.register(
        name="todo_write",
        description=(
            "Replace the current plan with a flat list of items. "
            "Each item has content and status (pending, in_progress, or completed). "
            "There are no ids or dependencies; send the full list every time."
        ),
        parameters={
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "content": {"type": "string"},
                            "status": {
                                "type": "string",
                                "enum": list(_STATUS_MARK),
                            },
                        },
                        "required": ["content", "status"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["items"],
            "additionalProperties": False,
        },
        handler=_todo_write,
    )


def _todo_write(ctx: ToolContext, items: list[dict[str, Any]]) -> str:
    ctx.todos.replace([Todo(**item) for item in items])
    return ctx.todos.as_prompt_block() or "(empty plan)"
