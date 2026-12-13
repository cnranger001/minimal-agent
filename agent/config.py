"""Runtime knobs for an agent run.

Keep policy (limits, model name, prompts) here so the loop stays generic.
Add a field when a new feature needs a default; don't scatter magic numbers.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from agent.instructions import INSTRUCTIONS_PATH, confirm_in_terminal, load_instructions


DEFAULT_MEMORY_PATH = Path("MEMORY.md")

PROVIDER_DEFAULTS = {
    "deepseek": ("https://tokenhub.tencentmaas.com/v1", "deepseek/deepseek-flash"),
    "openai": ("https://api.openai.com/v1", "gpt-4o-mini"),
}


@dataclass
class AgentConfig:
    """Settings for one agent (parent or child).

    Children receive a copy of the parent's config, with `model` optionally
    overridden by the `subagent` tool. Caps are enforced by the loop and
    the SubagentManager, not by the model.
    """

    model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", ""))
    base_url: str = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL", ""))
    api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""), repr=False)
    provider: str = "deepseek"

    max_turns: int = 20
    # Depth 0 is the parent. A child runs at depth 1. With the default cap of
    # 1, that child cannot spawn further children.
    max_subagent_depth: int = 1
    max_active_subagents: int = 8

    project_instructions: str = field(default_factory=load_instructions)
    instructions_path: Path = INSTRUCTIONS_PATH
    confirm_instructions: Callable[[str], bool] = field(default=confirm_in_terminal, repr=False)

    # Child agents use None to keep their notes private to their run.
    memory_path: Path | None = DEFAULT_MEMORY_PATH

    request_timeout: float = 60.0
    # How long subagent_wait will block if the caller does not pass a timeout.
    subagent_wait_timeout: float = 120.0

    system_prompt: str = (
        "You are a helpful agent. Use tools when they help you finish the goal. "
        "When the goal is done, reply with a final answer and no tool calls.\n\n"
        "Keep project rules in AGENTS.md separate from personal notes in MEMORY.md. "
        "Proactively use memory_write for lasting preferences, corrections, decisions "
        "and useful references, even when the user doesn't ask you to remember them. "
        "Save only new or changed information the user shared directly in chat "
        "that will help in future conversations. Respect requests to keep things out of memory. "
        "Skip ordinary questions and temporary tasks. Never save sensitive information, "
        "secrets or chat transcripts. Keep notes short and preserve other points in the same section.\n\n"
        "You can keep a flat plan with todo_write "
        "(statuses: pending, in_progress, completed; the list is replaced each call). "
        "You can delegate work with subagent, which returns the child's name "
        "immediately and does not wait. Use subagent_wait when you need that "
        "child's final text before you continue."
    )

    def __post_init__(self) -> None:
        base_url, model = PROVIDER_DEFAULTS[self.provider]
        self.base_url = self.base_url or base_url
        self.model = self.model or model
