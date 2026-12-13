"""Ask the model, run its tools, and repeat until it gives a final answer."""

from __future__ import annotations

from agent.artifacts import TOOLS
from agent.client import ModelClient
from agent.config import AgentConfig
from agent.hooks import HookList
from agent.memory import MemoryStore
from agent.memory_manager import MemoryManager
from agent.planning import TodoList
from agent.prompt import build_system_prompt
from agent.subagents import SUBAGENT_TOOL_NAMES, SubagentManager
from agent.tools import ToolContext, ToolRegistry
from agent.types import Message


def run(
    goal: str,
    *,
    config: AgentConfig,
    client: ModelClient,
    registry: ToolRegistry,
    hooks: HookList | None = None,
    history: list[Message] | None = None,
    memory: MemoryStore | None = None,
    defer_memory: bool = False,
    todos: TodoList | None = None,
    subagents: SubagentManager | None = None,
    depth: int = 0,
    name: str = "parent",
    model: str | None = None,
) -> str:
    """Run the agent until it gives a final answer or hits `config.max_turns`.

    `model` overrides `config.model` for this run only. Each child gets its
    own depth, name, memory and plan. Pass the same history list to continue
    a conversation. The system prompt is rebuilt each turn and stays out of it.
    """

    hooks = hooks or HookList()
    memory = memory or MemoryStore(path=config.memory_path)
    if memory.path is not None:
        memory.proposals.clear()
        memory.prepare(goal)
    todos = todos or TodoList()
    subagents = subagents or SubagentManager(
        run_fn=run,
        client=client,
        config=config,
        registry=registry,
        hooks=hooks,
        parent_depth=depth,
    )

    # Only the parent can ask the user to approve changes to shared rules.
    if depth > 0:
        registry = registry.without("instructions_write", *TOOLS)
    if depth >= config.max_subagent_depth:
        registry = registry.without(*SUBAGENT_TOOL_NAMES)

    ctx = ToolContext(
        config=config,
        memory=memory,
        todos=todos,
        subagents=subagents,
        depth=depth,
        name=name,
    )
    model_name = model or config.model
    messages = history if history is not None else []
    messages.append(Message(role="user", content=goal))
    hooks.on_agent_start(goal=goal, depth=depth, name=name)

    for turn_index in range(config.max_turns):
        # Include notes and plans written by tools on the previous turn.
        system = build_system_prompt(config, memory, todos, depth=depth, name=name)
        turn_messages = [Message(role="system", content=system), *messages]
        hooks.before_turn(messages=turn_messages, turn_index=turn_index, depth=depth, name=name)

        turn = client.complete(
            turn_messages,
            registry.specs(),
            model=model_name,
            on_delta=lambda delta: hooks.on_delta(delta, depth=depth, name=name),
        )
        hooks.after_turn(turn=turn, turn_index=turn_index, depth=depth, name=name)

        if not turn.tool_calls:
            answer = turn.content
            break

        messages.append(
            Message(role="assistant", content=turn.content or None, tool_calls=turn.tool_calls)
        )
        # Run in order so a single turn can start a child and then wait for it.
        for call in turn.tool_calls:
            hooks.before_tool(call=call, depth=depth, name=name)
            result = registry.call(ctx, call.name, call.arguments)
            hooks.after_tool(call=call, result=result, depth=depth, name=name)
            messages.append(
                Message(
                    role="tool",
                    name=call.name,
                    tool_call_id=call.id,
                    content=result,
                )
            )
    else:
        answer = f"Turn cap reached after {config.max_turns} turns without a final answer."

    messages.append(Message(role="assistant", content=answer))
    hooks.on_agent_end(answer=answer, depth=depth, name=name)
    # ChatSession combines proposals with the extractor after cancellation checks.
    # A standalone run has no background worker, so finish its proposals here.
    completed = answer.strip() and not answer.startswith("Turn cap reached")
    if not defer_memory and not depth and memory.proposals and completed:
        MemoryManager.review(memory.path, goal, memory.proposals, None, memory.trace)
        memory.refresh()
    return answer
