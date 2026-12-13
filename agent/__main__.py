"""Run `python -m agent` to start an interactive chat.

Gemini uses GEMINI_API_KEY. DeepSeek and OpenAI use OPENAI_API_KEY.
"""

from __future__ import annotations

import argparse

from agent.client import ModelClient
from agent.config import ACP_MODELS, GEMINI_CARBON, GEMMA_4, PROVIDER_DEFAULTS, AgentConfig
from agent.artifacts import Workspace
from agent.factory import build_default_registry, build_model_client
from agent.hooks import ChatHook, HookList
from agent.session import ChatSession
from agent.tools import ToolRegistry


def chat(config: AgentConfig, client: ModelClient, registry: ToolRegistry) -> None:
    """Keep the same conversation and tools for each prompt in this session."""
    session = ChatSession(config, client, registry, HookList([ChatHook()]))
    print(f"Files: {Workspace(config.workspace_id).root} | Vision: {config.vision_model}")

    print(f"Minimal Agent | {config.model} | Memory: {config.memory_model} | /dream to consolidate | /exit to quit.")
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
    finally:
        session.manager.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m agent",
        description="Start an interactive chat. Type /exit to quit.",
    )
    parser.add_argument("--model", help="Model name override.")
    parser.add_argument("--vision-model", choices=["off", "gemma", "gemini"], default="off",
                        help="Review PNG previews locally with Gemma or send to paid Gemini.")
    parser.add_argument("--memory-model", default="same", choices=["same", "manual", *ACP_MODELS],
                        help="Review with the chat model, use explicit proposals only, or select a reviewer.")
    parser.add_argument(
        "--provider",
        choices=PROVIDER_DEFAULTS,
        default="deepseek",
        help="DeepSeek Flash (default), local Gemma 4, Google Gemini 4 Carbon or OpenAI Chat Completions.",
    )
    args = parser.parse_args(argv)

    config = AgentConfig(provider=args.provider, memory_model=args.memory_model)
    config.vision_model = {"off": "off", "gemma": GEMMA_4, "gemini": GEMINI_CARBON}[args.vision_model]
    config.model = args.model or config.model
    if config.model in (GEMMA_4, GEMINI_CARBON):
        config.select_model(config.model)

    chat(config, build_model_client(config), build_default_registry())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
