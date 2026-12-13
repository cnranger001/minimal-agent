"""Minimal, extensible tool-calling agent.

Public surface is intentionally small: configure, register tools, hook the
loop, swap the model client, and `run()`.
"""

from agent.client import ModelClient, OpenAICompatClient
from agent.config import AgentConfig
from agent.deepseek import DeepSeekClient
from agent.factory import build_default_registry, build_model_client
from agent.gemini import GeminiClient
from agent.hooks import HookList, PrintHook
from agent.loop import run
from agent.memory import MemoryStore
from agent.memory_extractor import MemoryExtractor
from agent.memory_manager import MemoryManager
from agent.session import ChatSession
from agent.planning import TodoList
from agent.tools import ToolContext, ToolRegistry

__all__ = [
    "AgentConfig",
    "ChatSession",
    "DeepSeekClient",
    "GeminiClient",
    "HookList",
    "MemoryStore",
    "MemoryExtractor",
    "MemoryManager",
    "ModelClient",
    "OpenAICompatClient",
    "PrintHook",
    "TodoList",
    "ToolContext",
    "ToolRegistry",
    "build_default_registry",
    "build_model_client",
    "run",
]
