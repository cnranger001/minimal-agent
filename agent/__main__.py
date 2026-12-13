"""Run `python -m agent` to start an interactive chat.

Uses OPENAI_API_KEY and optional OPENAI_BASE_URL / OPENAI_MODEL overrides.
"""

from __future__ import annotations

import argparse

from agent.client import ModelClient, OpenAICompatClient
from agent.config import PROVIDER_DEFAULTS, AgentConfig
from agent.deepseek import DeepSeekClient
from agent.factory import build_default_registry
from agent.hooks import ChatHook, HookList
from agent.session import ChatSession
from agent.tools import ToolRegistry


def chat(config: AgentConfig, client: ModelClient, registry: ToolRegistry) -> None:
    """Keep the same conversation and tools for each prompt in this session."""
    session = ChatSession(config, client, registry, HookList([ChatHook()]))

    print(f"Minimal Agent | {config.model} | Type /exit to quit.")
    try:
        while True:
            goal = input("\nYou> ").strip()
            if goal.lower() in {"/exit", "/quit", "exit", "quit"}:
                break
            if not goal:
                continue
            session.ask(goal)
    except (EOFError, KeyboardInterrupt):
        print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m agent",
        description="Start an interactive chat. Type /exit to quit.",
    )
    parser.add_argument("--model", help="Model name override.")
    parser.add_argument(
        "--provider",
        choices=PROVIDER_DEFAULTS,
        default="deepseek",
        help="DeepSeek-direct with built-in web search (default) or OpenAI Chat Completions.",
    )
    args = parser.parse_args(argv)

    config = AgentConfig(provider=args.provider)
    config.model = args.model or config.model
    client_type = DeepSeekClient if config.provider == "deepseek" else OpenAICompatClient
    client = client_type(
        api_key=config.api_key,
        base_url=config.base_url,
        default_model=config.model,
        timeout=config.request_timeout,
    )

    chat(config, client, build_default_registry())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
