"""Expose the same ChatSession used by the CLI over ACP v1 on stdin/stdout."""

import asyncio
from concurrent.futures import CancelledError
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import acp
import httpx
from acp import schema as s

from agent.acp_io import TurnIO
from agent.client import ModelClient
from agent.config import ACP_MODELS, GEMINI_CARBON, GEMMA_4, AgentConfig
from agent.factory import build_default_registry, build_model_client
from agent.hooks import HookList
from agent.instructions import load_instructions
from agent.memory import MemoryStore
from agent.memory_manager import MemoryManager
from agent.memory_trace import Trace
from agent.metrics import summarize
from agent.session import ChatSession
from agent.types import AssistantTurn, StreamDelta, ToolCall


TOOL_KINDS = {
    "web_search_bing": "search",
    "web_search_deepseek": "search",
    "memory_read": "read",
    "memory_write": "edit",
    "instructions_write": "edit",
    "run_code": "execute",
    "render_file": "execute",
    "review_visuals": "read",
    "export_file": "edit",
}


class Updates:
    """Translate parent agent hooks and approval requests into ACP messages."""

    def __init__(self, client: acp.Client, session_id: str, instructions: Path):
        self.client = client
        self.session_id = session_id
        self.instructions = instructions
        self.io = TurnIO()
        self.tools = {}
        self.started = {}
        self.usage = {}
        self.edits = []
        self.turns = []
        self.streamed = False
        self.needs_another_turn = False

    def send(self, update):
        message = self.client.session_update(session_id=self.session_id, update=update)
        self.io.submit(message).result()

    def trace(self, exchange: str) -> Trace:
        """Late events still belong to the original exchange, even in a different chat."""
        if not exchange:
            return Trace()

        def publish(event):
            meta = {"minimal-agent/memory": {**event, "exchange": exchange}}
            review = event["method"] == "MemoryManager.review"
            tool_id = "memory-" + (exchange if review else event["id"])
            if event["status"] == "queued" or (not review and event["status"] == "running"):
                update = s.ToolCallStart(tool_call_id=tool_id, title=event["method"],
                                         status="pending" if review else "in_progress", field_meta=meta)
            else:
                status = {"running": "in_progress", "failed": "failed"}.get(event["status"], "completed")
                update = s.ToolCallProgress(tool_call_id=tool_id, status=status, field_meta=meta)
            if not self.io.loop.is_closed():
                asyncio.run_coroutine_threadsafe(
                    self.client.session_update(session_id=self.session_id, update=update), self.io.loop
                )
        return Trace(publish)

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
            self.send(s.ToolCallStart(
                tool_call_id=tool_id, title=name, name=name, status="in_progress",
                kind=TOOL_KINDS.get(name, "other"),
            ))

    def after_turn(self, *, depth: int, turn: AssistantTurn, name: str, **_):
        self.io.check()
        for call in turn.tool_calls:
            self.usage[(name, call.id)] = {
                "input": turn.metrics.input_tokens, "output": turn.metrics.output_tokens,
                "calls": len(turn.tool_calls),
            }
        if depth:
            return
        self.turns.append(turn.metrics)
        self.needs_another_turn = bool(turn.tool_calls)
        if self.needs_another_turn and self.streamed:
            self.text("\n\n")
            self.streamed = False

    def before_tool(self, *, call: ToolCall, depth: int, name: str, **_):
        self.io.check()
        key = (name, call.id)
        tool_id = self.tools.pop(call.id, None) if not depth else None
        if not tool_id:
            tool_id = uuid4().hex
            self.send(s.ToolCallStart(tool_call_id=tool_id, title=call.name, name=call.name,
                                      kind=TOOL_KINDS.get(call.name, "other"), status="in_progress"))
        if call.name == "instructions_write":
            self.edits.append(tool_id)
        self.started[key] = tool_id, perf_counter()
        self.send(s.ToolCallProgress(tool_call_id=tool_id, raw_input=call.arguments, status="in_progress",
                                     field_meta={"minimal-agent/agent": name,
                                                 "minimal-agent/usage": self.usage.pop(key, {})}))

    def after_tool(self, *, call: ToolCall, result: str, depth: int, name: str, **_):
        tool_id, start = self.started.pop((name, call.id))
        meta = {"minimal-agent/ms": round(1000 * (perf_counter() - start))}
        if getattr(result, "artifact", None):
            meta["minimal-agent/artifact"] = result.artifact
        self.send(s.ToolCallProgress(
            tool_call_id=tool_id, title=call.name, field_meta=meta, raw_output=str(result),
            status="failed" if getattr(result, "failed", False) else "completed",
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
        self.models = ACP_MODELS.copy()
        self.memory_manager = MemoryManager()

    def model_client(self, config: AgentConfig, model: str) -> ModelClient:
        config.select_model(model)
        return build_model_client(config)

    def model_options(self, current: str, reviewer: str, vision: str):
        descriptions = {GEMMA_4: "Local · llama-server", GEMINI_CARBON: "Cloud · Google API · Paid"}
        options = []
        for value, name in self.models.items():
            options.append(s.SessionConfigSelectOption(
                value=value, name=name,
                description=descriptions.get(value, "Cloud · Tencent TokenHub"),
            ))
        memory_options = [
            s.SessionConfigSelectOption(value="same", name="Same as chat"),
            s.SessionConfigSelectOption(value="manual", name="Proposals only"),
            *options,
        ]
        return [s.SessionConfigOptionSelect(
            id="model", name="Model", category="model", current_value=current, options=options,
        ), s.SessionConfigOptionSelect(
            id="memory_model", name="Memory extractor", current_value=reviewer, options=memory_options,
        ), s.SessionConfigOptionSelect(
            id="vision_model", name="Visual review", current_value=vision, options=[
                s.SessionConfigSelectOption(value="off", name="Structural checks only"),
                s.SessionConfigSelectOption(value=GEMMA_4, name="Gemma 4 · Local", description="Requires image support"),
                s.SessionConfigSelectOption(value=GEMINI_CARBON, name="Gemini 4 Carbon · Paid",
                                            description="Sends screenshots to Google"),
            ],
        )]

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
                field_meta={"minimal-agent/readNote": True, "minimal-agent/memoryTrace": True},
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
            memory_path=root / "MEMORY.md", workspace_id=session_id,
        )
        # A removed built-in model must not reappear as the default.
        if config.model not in ACP_MODELS:
            self.models.setdefault(config.model, config.model)
        current = config.model if config.model in self.models else next(iter(self.models))
        client = self.model_client(config, current)
        self.sessions[session_id] = ChatSession(config, client, self.registry, HookList(), self.memory_manager)
        return s.NewSessionResponse(
            session_id=session_id,
            config_options=self.model_options(config.model, config.memory_model, config.vision_model),
            field_meta={
                "minimal-agent/model": config.model,
                "minimal-agent/tools": sorted(self.registry.names()),
            },
        )

    def session(self, session_id: str) -> ChatSession:
        if session_id not in self.sessions:
            raise acp.RequestError.resource_not_found()
        return self.sessions[session_id]

    async def set_config_option(self, session_id: str, config_id: str, value: str | bool, **_):
        chat = self.session(session_id)
        if session_id in self.active:
            raise acp.RequestError.invalid_params()
        if config_id == "model" and value in self.models:
            chat.set_client(self.model_client(chat.config, value))
        elif config_id == "memory_model" and value in ("same", "manual", *self.models):
            chat.config.memory_model = value
        elif config_id == "vision_model" and value in ("off", GEMMA_4, GEMINI_CARBON):
            chat.config.vision_model = value
        else:
            raise acp.RequestError.invalid_params()
        return s.SetSessionConfigOptionResponse(
            config_options=self.model_options(chat.config.model, chat.config.memory_model, chat.config.vision_model)
        )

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
        """Read only registered session artifacts or the two project notes."""
        if method == "minimal-agent/artifact":
            workspace = self.session(params.get("sessionId")).config.workspace
            if not workspace:
                raise acp.RequestError.resource_not_found()
            try:
                return workspace.read(params.get("id"), params.get("page"), params.get("source"))
            except (KeyError, ValueError, TypeError, OSError):
                raise acp.RequestError.invalid_params() from None
        if method != "minimal-agent/read_note":
            raise acp.RequestError.method_not_found("_" + method)
        config = self.session(params.get("sessionId")).config
        files = {"MEMORY.md": config.memory_path, "AGENTS.md": config.instructions_path}
        path = files.get(params.get("note"))
        if path is None:
            raise acp.RequestError.invalid_params()
        if path == config.memory_path:
            store = MemoryStore(path)
            result = {"text": store.as_prompt_block(all_notes=True)}
            if params.get("includeVersions"):
                result["versions"] = store.timeline()
            return result
        return {"text": path.read_text(encoding="utf-8-sig") if path.exists() else ""}

    async def prompt(self, session_id: str, prompt: list, **_):
        chat = self.session(session_id)
        goal = "\n".join(block.text for block in prompt if block.type == "text").strip()
        if not goal or session_id in self.active:
            raise acp.RequestError.invalid_params()

        config = chat.config
        config.project_instructions = load_instructions(config.instructions_path)
        updates = Updates(self.client, session_id, config.instructions_path)
        exchange = (prompt[0].field_meta or {}).get("minimal-agent/exchange", "")
        trace = updates.trace(exchange)
        config.confirm_instructions = updates.confirm
        config.check = updates.io.check
        chat.hooks = HookList([updates])
        chat.subagents.hooks = chat.hooks
        chat.client.stream = updates.io.stream
        if config.model == GEMMA_4:
            chat.client.count_reasoning = updates.io.count_reasoning
        self.active[session_id] = updates.io
        # Leave completed exchanges intact when a request fails or is cancelled.
        start = len(chat.history)
        completed = False
        try:
            answer = await asyncio.to_thread(chat.ask, goal, trace, defer_review=True)
            updates.io.check()
            chat.review(goal, answer)
            completed = True
            reason = "max_turn_requests" if updates.needs_another_turn else "end_turn"
            return s.PromptResponse(
                stop_reason=reason,
                field_meta={"minimal-agent/metrics": summarize(updates.turns)} if updates.turns else {},
            )
        except CancelledError:
            return s.PromptResponse(stop_reason="cancelled")
        except httpx.HTTPStatusError as error:
            code = error.response.status_code
            if code == 403 and config.provider == "gemini":
                hint = (
                    "A key was sent. Check the project's API access in Google AI Studio."
                    if config.api_key else
                    "No key was loaded. Set GEMINI_API_KEY and restart the app."
                )
                raise acp.RequestError(-32603, f"Gemini denied access (HTTP 403). {hint}") from error
            raise acp.RequestError(-32603, f"Model returned HTTP {code}.") from error
        except httpx.RequestError as error:
            if config.model == GEMMA_4:
                raise acp.RequestError(-32603, f"Could not reach Gemma 4. Check llama-server at {config.base_url}.") from error
            raise acp.RequestError(-32603, "Could not reach the model.") from error
        finally:
            self.active.pop(session_id)
            if not completed:
                del chat.history[start:]

    async def cancel(self, session_id: str, **_):
        if session_id in self.active:
            self.active[session_id].cancel()


async def serve():
    agent = MinimalAgent()
    try:
        await acp.run_agent(agent)
    finally:
        await asyncio.to_thread(agent.memory_manager.close)


def main():
    asyncio.run(serve())


if __name__ == "__main__":
    main()
