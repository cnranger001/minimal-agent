"""The CLI and ACP server keep one ChatSession per conversation."""

from agent.client import ModelClient
from agent.config import AgentConfig
from agent.hooks import HookList
from agent.loop import run
from agent.memory import MemoryStore
from agent.planning import TodoList
from agent.subagents import SubagentManager
from agent.tools import ToolRegistry
from agent.types import Message


class ChatSession:
    def __init__(
        self, config: AgentConfig, client: ModelClient, registry: ToolRegistry, hooks: HookList
    ):
        self.config = config
        self.client = client
        self.registry = registry
        self.hooks = hooks
        self.history: list[Message] = []
        self.memory = MemoryStore(config.memory_path)
        self.todos = TodoList()
        self.subagents = SubagentManager(
            run_fn=run, client=client, config=config, registry=registry, hooks=hooks, parent_depth=0
        )

    def ask(self, goal: str) -> str:
        return run(
            goal,
            config=self.config,
            client=self.client,
            registry=self.registry,
            hooks=self.hooks,
            history=self.history,
            memory=self.memory,
            todos=self.todos,
            subagents=self.subagents,
        )
