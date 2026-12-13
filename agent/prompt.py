"""Build the per-turn system message.

Memory and the plan are prepended here, not stuffed into the user message,
so they stay visible even as the conversation grows. Rebuild every turn
because tools may have changed both stores since the last call.
"""

from __future__ import annotations

from datetime import date

from agent.artifacts import GUIDE
from agent.config import AgentConfig
from agent.memory import MemoryStore
from agent.planning import TodoList


def build_system_prompt(
    config: AgentConfig,
    memory: MemoryStore,
    todos: TodoList,
    *,
    depth: int,
    name: str,
) -> str:
    parts = [
        config.system_prompt.strip(),
        f"\n## Agent\n- name: {name}\n- depth: {depth}",
        f"- local date: {date.today().isoformat()}",
    ]
    if depth == 0:
        parts.append(GUIDE)
    if depth >= config.max_subagent_depth:
        # Children should not try to delegate; the tools are also removed,
        # but spelling it out in the prompt avoids wasted tool calls.
        parts.append(
            "- note: you cannot spawn subagents at this depth; do the work yourself."
        )
    if config.project_instructions:
        parts.append("\n## Project instructions (AGENTS.md)\n" + config.project_instructions)
    memory_block = memory.index if memory.path is not None else memory.as_prompt_block()
    if memory_block:
        parts.append("\n" + memory_block)
    plan_block = todos.as_prompt_block()
    if plan_block:
        parts.append("\n" + plan_block)
    return "\n".join(parts).strip() + "\n"
