"""The CLI and ACP server keep one ChatSession per conversation."""

from agent.client import ModelClient
from agent.config import AgentConfig
from agent.hooks import HookList
from agent.loop import run
from agent.memory import MemoryStore
from agent.memory_extractor import MemoryExtractor
from agent.memory_manager import MemoryManager
from agent.memory_trace import Trace
from agent.planning import TodoList
from agent.subagents import SubagentManager
from agent.tools import ToolRegistry
from agent.types import Message


class ChatSession:
    def __init__(
        self, config: AgentConfig, client: ModelClient, registry: ToolRegistry, hooks: HookList,
        manager: MemoryManager | None = None,
    ):
        self.config = config
        self.client = client
        self.registry = registry
        self.hooks = hooks
        self.history: list[Message] = []
        self.memory = MemoryStore(None)
        self.manager = manager or MemoryManager()
        self.last_review = None
        self.todos = TodoList()
        self.subagents = SubagentManager(
            run_fn=run, client=client, config=config, registry=registry, hooks=hooks, parent_depth=0
        )

    def set_client(self, client: ModelClient) -> None:
        """A model switch keeps the same tools and conversation."""
        self.client = client
        self.subagents.client = client

    def ask(self, goal: str, trace: Trace | None = None, *, defer_review: bool = False) -> str:
        if goal == "/dream" and self.config.memory_path:
            answer = self.manager.dream(self.config.memory_path, trace or Trace())
            self.hooks.on_agent_start(goal=goal, depth=0, name="parent")
            self.hooks.on_agent_end(answer=answer, depth=0, name="parent")
            return answer
        if self.config.memory_path is not None:
            self.memory = MemoryStore(self.config.memory_path, trace)
        answer = run(
            goal,
            config=self.config,
            client=self.client,
            registry=self.registry,
            hooks=self.hooks,
            history=self.history,
            memory=self.memory,
            defer_memory=True,
            todos=self.todos,
            subagents=self.subagents,
        )
        if not defer_review:
            self.review(goal, answer)
            if self.config.memory_model == "manual" and self.last_review:
                self.last_review.result()
        return answer

    def review(self, goal: str, answer: str):
        """Called once for the whole reply, never for individual tool loops or children."""
        if goal == "/dream":
            return
        if not answer.strip() or answer.startswith("Turn cap reached") or self.config.memory_path is None:
            self.memory.trace.send({"method": "MemoryManager.review", "status": "skipped",
                                    "output": {"reason": "No completed reply."}})
            return
        extractor = None
        if self.config.memory_model != "manual":
            extractor = MemoryExtractor(self.config, self.client)
        self.last_review = self.manager.schedule(
            self.config.memory_path, goal, self.memory.proposals, extractor, self.memory.trace,
        )
