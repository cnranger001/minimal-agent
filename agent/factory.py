"""Build the selected model client and the shared tool registry."""

from __future__ import annotations

from agent.artifacts import register_artifacts
from agent.builtins import register_builtin_tools
from agent.client import ModelClient, OpenAICompatClient
from agent.config import AgentConfig
from agent.deepseek import MessagesClient
from agent.gemini import GeminiClient
from agent.instructions import register_instruction_tool
from agent.memory import register_memory_tools
from agent.planning import register_planning_tools
from agent.subagents import register_subagent_tools
from agent.tools import ToolRegistry
from agent.web_search import register_web_search


def build_model_client(config: AgentConfig) -> ModelClient:
    client_type = {
        "deepseek": MessagesClient,
        "gemma": MessagesClient,
        "gemini": GeminiClient,
        "openai": OpenAICompatClient,
    }[config.provider]
    return client_type(
        api_key=config.api_key, base_url=config.base_url, default_model=config.model,
        timeout=config.request_timeout,
    )


def build_default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    register_builtin_tools(registry)
    register_instruction_tool(registry)
    register_memory_tools(registry)
    register_planning_tools(registry)
    register_subagent_tools(registry)
    register_web_search(registry)
    register_artifacts(registry)
    return registry
