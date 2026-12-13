"""Minimal, extensible tool-calling agent.

Public surface is intentionally small: configure, register tools, hook the
loop, swap the model client, and `run()`.
"""

from agent.client import ModelClient, OpenAICompatClient
from agent.config import AgentConfig
from agent.deepseek import DeepSeekClient
from agent.factory import build_default_registry
from agent.hooks import HookList, PrintHook
from agent.loop import run
from agent.memory import MemoryStore
from agent.planning import TodoList
from agent.tools import ToolContext, ToolRegistry

__all__ = [
    "AgentConfig",
    "DeepSeekClient",
    "HookList",
    "MemoryStore",
    "ModelClient",
    "OpenAICompatClient",
    "PrintHook",
    "TodoList",
    "ToolContext",
    "ToolRegistry",
    "build_default_registry",
    "run",
]
