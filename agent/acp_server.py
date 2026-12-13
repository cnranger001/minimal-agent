"""Expose the same ChatSession used by the CLI over ACP v1 on stdin/stdout."""

import asyncio
from concurrent.futures import CancelledError
from pathlib import Path
from uuid import uuid4

import acp
import httpx
from acp import schema as s

from agent.acp_io import TurnIO
from agent.config import AgentConfig
from agent.deepseek import DeepSeekClient
from agent.factory import build_default_registry
from agent.hooks import HookList
from agent.instructions import load_instructions
from agent.memory import MemoryStore
from agent.session import ChatSession
from agent.types import AssistantTurn, StreamDelta, ToolCall


TOOL_KINDS = {
    "web_search": "search",
    "memory_read": "read",
    "memory_write": "edit",
    "instructions_write": "edit",
}


class Updates:
    """Translate parent agent hooks and approval requests into ACP messages."""

    def __init__(self, client: acp.Client, session_id: str, instructions: Path):
        self.client = client
        self.session_id = session_id
        self.instructions = instructions
        self.io = TurnIO()
        self.tools = {}
        self.searches = []
        self.edits = []
        self.streamed = False
        self.needs_another_turn = False

    def send(self, update):
        message = self.client.session_update(session_id=self.session_id, update=update)
        self.io.submit(message).result()

    def text(self, text: str):
        self.send(s.AgentMessageChunk(content=s.TextContentBlock(text=text)))

    def on_delta(self, delta: StreamDelta, *, depth: int, **_):
        if depth:
            return
        self.io.check()
        if delta.text:
            self.streamed = True
            self.text(delta.text)
        if delta.tool_name:
            name = delta.tool_name
            tool_id = uuid4().hex
            self.tools[delta.tool_call_id] = tool_id
            if name == "instructions_write":
                self.edits.append(tool_id)
            if name == "web_search":
                self.searches.append(tool_id)
            self.send(s.ToolCallStart(
                tool_call_id=tool_id, title=name, name=name, status="in_progress",
                kind=TOOL_KINDS.get(name, "other"),
            ))

    def after_turn(self, *, depth: int, turn: AssistantTurn, **_):
        if depth:
            return
        self.io.check()
        for tool_id in self.searches:
            self.send(s.ToolCallProgress(tool_call_id=tool_id, status="completed"))
        self.searches.clear()
        self.needs_another_turn = bool(turn.tool_calls)
        if self.needs_another_turn and self.streamed:
            self.text("\n\n")
            self.streamed = False

    def after_tool(self, *, call: ToolCall, result: str, depth: int, **_):
        if depth == 0:
            self.send(s.ToolCallProgress(
                tool_call_id=self.tools.pop(call.id), title=call.name, status="completed",
                content=[s.ContentToolCallContent(content=s.TextContentBlock(text=result))],
            ))

    def on_agent_end(self, *, answer: str, depth: int, **_):
        if depth == 0 and not self.streamed:
            self.text(answer)

    def confirm(self, content: str) -> bool:
        diff = s.FileEditToolCallContent(
            path=str(self.instructions), old_text=load_instructions(self.instructions), new_text=content,
        )
        request = self.client.request_permission(
            session_id=self.session_id,
            tool_call=s.ToolCallUpdate(
                tool_call_id=self.edits.pop(0), title="Update AGENTS.md", kind="edit", content=[diff],
            ),
            options=[
                s.PermissionOption(option_id="save", name="Save instructions", kind="allow_once"),
                s.PermissionOption(option_id="decline", name="Cancel", kind="reject_once"),
            ],
        )
        outcome = self.io.submit(request).result().outcome
        self.io.check()
        return outcome.outcome == "selected" and outcome.option_id == "save"


class MinimalAgent(acp.Agent):
    def __init__(self):
        self.sessions: dict[str, ChatSession] = {}
        self.active: dict[str, TurnIO] = {}
        self.registry = build_default_registry()

    def on_connect(self, conn: acp.Client):
        self.client = conn

    async def initialize(self, protocol_version: int, **_):
        return s.InitializeResponse(
            protocol_version=acp.PROTOCOL_VERSION,
            agent_info=s.Implementation(name="minimal-agent", title="Minimal Agent", version="0.1.0"),
            agent_capabilities=s.AgentCapabilities(
                session_capabilities=s.SessionCapabilities(
                    list=s.SessionListCapabilities(), delete=s.SessionDeleteCapabilities(),
                ),
                field_meta={"minimal-agent/readNote": True},
            ),
            auth_methods=[],
        )

    async def new_session(self, cwd: str, **_):
        root = Path(cwd)
        if not root.is_absolute() or not root.is_dir():
            raise acp.RequestError.invalid_params({"cwd": "Choose an absolute project directory."})
        session_id = uuid4().hex
        config = AgentConfig(
            instructions_path=root / "AGENTS.md", project_instructions="",
            memory_path=root / "MEMORY.md",
        )
        model = DeepSeekClient(
            api_key=config.api_key, base_url=config.base_url, default_model=config.model,
            timeout=config.request_timeout,
        )
        self.sessions[session_id] = ChatSession(config, model, self.registry, HookList())
        return s.NewSessionResponse(
            session_id=session_id,
            field_meta={
                "minimal-agent/model": config.model,
                "minimal-agent/tools": sorted(self.registry.names()) + ["web_search"],
            },
        )

    def session(self, session_id: str) -> ChatSession:
        if session_id not in self.sessions:
            raise acp.RequestError.resource_not_found()
        return self.sessions[session_id]

    async def list_sessions(self, cwd=None, **_):
        return s.ListSessionsResponse(sessions=[
            s.SessionInfo(session_id=key, cwd=str(chat.config.instructions_path.parent))
            for key, chat in self.sessions.items()
            if not cwd or Path(cwd) == chat.config.instructions_path.parent
        ])

    async def delete_session(self, session_id: str, **_):
        await self.cancel(session_id)
        self.sessions.pop(session_id, None)
        return s.DeleteSessionResponse()

    async def ext_method(self, method: str, params: dict):
        """A read-only extension for the two project panels, never arbitrary paths."""
        if method != "minimal-agent/read_note":
            raise acp.RequestError.method_not_found("_" + method)
        config = self.session(params.get("sessionId")).config
        files = {"MEMORY.md": config.memory_path, "AGENTS.md": config.instructions_path}
        path = files.get(params.get("note"))
        if path is None:
            raise acp.RequestError.invalid_params()
        return {"text": path.read_text(encoding="utf-8-sig") if path.exists() else ""}

    async def prompt(self, session_id: str, prompt: list, **_):
        chat = self.session(session_id)
        goal = "\n".join(block.text for block in prompt if block.type == "text").strip()
        if not goal or session_id in self.active:
            raise acp.RequestError.invalid_params()

        config = chat.config
        config.project_instructions = load_instructions(config.instructions_path)
        chat.memory = MemoryStore(config.memory_path)
        updates = Updates(self.client, session_id, config.instructions_path)
        config.confirm_instructions = updates.confirm
        chat.hooks = HookList([updates])
        chat.client.stream = updates.io.stream
        self.active[session_id] = updates.io
        # Leave completed exchanges intact when a request fails or is cancelled.
        start = len(chat.history)
        completed = False
        try:
            await asyncio.to_thread(chat.ask, goal)
            updates.io.check()
            completed = True
            reason = "max_turn_requests" if updates.needs_another_turn else "end_turn"
            return s.PromptResponse(stop_reason=reason)
        except CancelledError:
            return s.PromptResponse(stop_reason="cancelled")
        except httpx.HTTPStatusError as error:
            code = error.response.status_code
            raise acp.RequestError(-32603, f"Model returned HTTP {code}.") from error
        except httpx.RequestError as error:
            raise acp.RequestError(-32603, "Could not reach the model.") from error
        finally:
            self.active.pop(session_id)
            if not completed:
                del chat.history[start:]

    async def cancel(self, session_id: str, **_):
        if session_id in self.active:
            self.active[session_id].cancel()


def main():
    asyncio.run(acp.run_agent(MinimalAgent()))


if __name__ == "__main__":
    main()
