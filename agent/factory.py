"""Default wiring: a registry with the core tools installed.

Call this when you want the batteries-included agent. Tests can start
from this and add/remove tools, or build a registry from scratch.
"""

from __future__ import annotations

from agent.builtins import register_builtin_tools
from agent.instructions import register_instruction_tool
from agent.memory import register_memory_tools
from agent.planning import register_planning_tools
from agent.subagents import register_subagent_tools
from agent.tools import ToolRegistry


def build_default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    register_builtin_tools(registry)
    register_instruction_tool(registry)
    register_memory_tools(registry)
    register_planning_tools(registry)
    register_subagent_tools(registry)
    return registry
