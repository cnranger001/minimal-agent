"""ACP wire tests. Use a real stdio subprocess without Electron or a model key."""

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import acp
import httpx
from acp import schema as s

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.acp_server import MinimalAgent
from agent.memory import MemoryStore
from agent.config import DEEPSEEK_FLASH, GEMINI_BASE_URL, GEMINI_CARBON, GEMMA_4, TOKENHUB_URL
from agent.tools import ToolContext


class SearchTest(unittest.TestCase):
    def test_gemini_403_distinguishes_missing_and_rejected_credentials(self):
        for key, hint in [("", "No key was loaded"), ("private-key", "A key was sent")]:
            with (
                self.subTest(hint=hint),
                tempfile.TemporaryDirectory() as root,
                patch.dict("os.environ", {"GEMINI_API_KEY": key}, clear=True),
            ):
                agent = MinimalAgent()
                agent.on_connect(None)
                session = asyncio.run(agent.new_session(str(Path(root).resolve())))
                sid = session.session_id
                asyncio.run(agent.set_config_option(sid, "model", GEMINI_CARBON))
                error = httpx.HTTPStatusError(
                    "private details", request=httpx.Request("POST", GEMINI_BASE_URL),
                    response=httpx.Response(403, text="private details"),
                )
                with patch("agent.acp_io.TurnIO.stream", side_effect=error) as stream:
                    with self.assertRaises(acp.RequestError) as caught:
                        asyncio.run(agent.prompt(sid, [s.TextContentBlock(text="Hi")]))
                self.assertEqual(stream.call_args.args[0].get_header("X-goog-api-key"), key)
                message = str(caught.exception)
                self.assertIn(hint, message)
                self.assertIn("403", message)
                self.assertNotIn("private", message)
                self.assertEqual(agent.sessions[sid].history, [])

    def test_gemini_credentials_stay_separate_when_switching_and_searching(self):
        env = {"GEMINI_API_KEY": "google-secret", "OPENAI_API_KEY": "tencent-secret"}
        with tempfile.TemporaryDirectory() as root, patch.dict("os.environ", env, clear=True):
            agent = MinimalAgent()
            session = asyncio.run(agent.new_session(str(Path(root).resolve())))
            chat = agent.sessions[session.session_id]
            for model, key in [(GEMINI_CARBON, "google-secret"), (GEMMA_4, ""), (DEEPSEEK_FLASH, "tencent-secret")]:
                options = asyncio.run(agent.set_config_option(session.session_id, "model", model))
                self.assertNotIn("-secret", options.model_dump_json())
                self.assertEqual(chat.client.api_key, key)
                self.assertEqual(chat.config.tokenhub_api_key, "tencent-secret")
                if model == GEMINI_CARBON:
                    self.assertEqual(chat.client.base_url, GEMINI_BASE_URL)
                    ctx = ToolContext(chat.config, chat.memory, chat.todos, chat.subagents, 0, "parent")
                    with patch("urllib.request.urlopen", side_effect=TimeoutError) as send:
                        chat.registry.call(ctx, "web_search_deepseek", {"query": "Python"})
                    request = send.call_args.args[0]
                    self.assertEqual(request.full_url, TOKENHUB_URL + "/messages")
                    self.assertEqual(request.get_header("X-api-key"), "tencent-secret")
                    self.assertIsNone(request.get_header("X-goog-api-key"))
                    self.assertNotIn(b"google-secret", request.data)

    def test_gemma_only_picker_keeps_both_searches_after_auth_error(self):
        with tempfile.TemporaryDirectory() as root, patch.dict("os.environ", {"OPENAI_API_KEY": "test"}, clear=True):
            agent = MinimalAgent()
            agent.models = {GEMMA_4: "Gemma 4"}
            session = asyncio.run(agent.new_session(str(Path(root).resolve())))
            picker, reviewer, vision = session.config_options
            self.assertEqual(vision.current_value, "off")
            self.assertEqual([item.value for item in picker.options], [GEMMA_4])
            self.assertEqual(picker.current_value, GEMMA_4)
            chat = agent.sessions[session.session_id]
            self.assertEqual(chat.client.api_key, "")
            ctx = ToolContext(chat.config, chat.memory, chat.todos, chat.subagents, 0, "parent")
            error = HTTPError("https://tokenhub.tencentmaas.com/v1/messages", 401, "Unauthorized", {}, None)
            with (
                patch("agent.web_search.urllib.request.urlopen", side_effect=error),
                patch("agent.web_search.subprocess.run") as curl,
            ):
                args = {"query": "example"}
                self.assertIn("401", chat.registry.call(ctx, "web_search_deepseek", args))
                curl.assert_not_called()
                feed = b"<rss><channel><item><link>https://example.com</link></item></channel></rss>"
                curl.return_value = subprocess.CompletedProcess(["curl"], 0, feed, b"200")
                self.assertIn("https://example.com", chat.registry.call(ctx, "web_search_bing", args))


class ProtocolTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.process = subprocess.Popen(
            [sys.executable, "-B", "-m", "agent.acp_server"],
            cwd=Path(__file__).resolve().parents[1],
            env={**os.environ, "OPENAI_API_KEY": "test", "OPENAI_BASE_URL": "http://127.0.0.1:1",
                 "OPENAI_MODEL": "deepseek/deepseek-flash", "GEMINI_API_KEY": "test-google"},
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
        )
        self.addCleanup(self.close)
        self.counter = 0
        self.info = self.call("initialize", protocolVersion=1, clientCapabilities={})

    def close(self):
        self.process.stdin.close()
        self.process.wait(timeout=10)
        self.process.stdout.close()

    def call(self, method, **params):
        self.counter += 1
        request = {"jsonrpc": "2.0", "id": self.counter, "method": method, "params": params}
        print(json.dumps(request), file=self.process.stdin, flush=True)
        response = json.loads(self.process.stdout.readline())
        self.assertEqual(response["jsonrpc"], "2.0")
        self.assertEqual(response["id"], self.counter)
        return response

    def new(self):
        result = self.call("session/new", cwd=str(self.root), mcpServers=[])["result"]
        return result["sessionId"]

    def test_session_lifecycle(self):
        self.assertEqual(self.info["result"]["protocolVersion"], 1)
        caps = self.info["result"]["agentCapabilities"]["sessionCapabilities"]
        self.assertIn("delete", caps)
        first, second = self.new(), self.new()
        self.assertNotEqual(first, second)
        self.call("session/delete", sessionId=first)
        sessions = self.call("session/list")["result"]["sessions"]
        self.assertEqual(sessions, [{"sessionId": second, "cwd": str(self.root)}])
        reply = self.call("session/prompt", sessionId=first, prompt=[{"type": "text", "text": "Hi"}])
        self.assertEqual(reply["error"]["code"], -32002)

    def test_read_only_extension(self):
        session = self.new()
        for name in ("MEMORY.md", "AGENTS.md"):
            reply = self.call("_minimal-agent/read_note", sessionId=session, note=name)
            self.assertEqual(reply["result"], {"text": ""})
        self.assertEqual(list(self.root.iterdir()), [])
        other = self.call("_minimal-agent/read_note", sessionId=session, note="../other.txt")
        self.assertEqual(other["error"]["code"], -32602)
        self.assertEqual(self.call("_unknown")["error"]["code"], -32601)

    def test_timeline_requires_explicit_opt_in(self):
        session = self.new()
        store = MemoryStore(self.root / "MEMORY.md")
        store.write("Language", "Python")
        store.write("Language", "TypeScript")
        params = dict(sessionId=session, note="MEMORY.md")
        default = self.call("_minimal-agent/read_note", **params)["result"]
        self.assertNotIn("Python", default["text"])
        self.assertNotIn("versions", default)
        full = self.call("_minimal-agent/read_note", **params, includeVersions=True)["result"]
        self.assertEqual([v["state"] for v in full["versions"]], ["Active", "Superseded"])
        self.assertEqual(full["versions"][0]["valid_from"], full["versions"][1]["valid_until"])

    def test_model_picker(self):
        first = self.call("session/new", cwd=str(self.root), mcpServers=[])["result"]
        picker, reviewer, vision = first["configOptions"]
        self.assertEqual(vision["currentValue"], "off")
        self.assertEqual(reviewer["currentValue"], "same")
        self.assertEqual(reviewer["id"], "memory_model")
        self.assertEqual((picker["id"], picker["category"], picker["type"]), ("model", "model", "select"))
        flash, gemma, gemini = picker["options"]
        self.assertEqual([item["name"] for item in picker["options"]],
                         ["DeepSeek Flash", "Gemma 4", "Gemini 4 Carbon"])
        self.assertEqual(gemini["value"], "gemini-4-carbon")
        self.assertIn("Google", gemini["description"])
        self.assertIn("Paid", gemini["description"])
        self.assertEqual(picker["currentValue"], flash["value"])
        tools = first["_meta"]["minimal-agent/tools"]
        self.assertEqual([name for name in tools if name.startswith("web_search")],
                         ["web_search_bing", "web_search_deepseek"])
        self.assertEqual(len(tools), 14)
        self.assertTrue({"run_code", "render_file", "review_visuals", "export_file"} <= set(tools))

        def switch(value):
            return self.call("session/set_config_option", sessionId=first["sessionId"],
                             configId="model", value=value)

        changed, _, _ = switch(gemma["value"])["result"]["configOptions"]
        self.assertEqual(changed["currentValue"], gemma["value"])
        changed, _, _ = switch(gemini["value"])["result"]["configOptions"]
        self.assertEqual(changed["currentValue"], GEMINI_CARBON)
        other = self.call("session/new", cwd=str(self.root), mcpServers=[])["result"]
        self.assertEqual(other["configOptions"], [picker, reviewer, vision])
        self.assertEqual(switch("unknown")["error"]["code"], -32602)
        self.assertEqual(switch(flash["value"])["result"]["configOptions"], [picker, reviewer, vision])
        selected = self.call("session/set_config_option", sessionId=first["sessionId"],
                             configId="vision_model", value=gemma["value"])
        self.assertEqual(selected["result"]["configOptions"][2]["currentValue"], GEMMA_4)
        selected = self.call("session/set_config_option", sessionId=first["sessionId"],
                             configId="memory_model", value=gemma["value"])
        self.assertEqual(selected["result"]["configOptions"][1]["currentValue"], gemma["value"])


if __name__ == "__main__":
    unittest.main()
