"""ACP wire tests. Use a real stdio subprocess without Electron or a model key."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class ProtocolTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.process = subprocess.Popen(
            [sys.executable, "-B", "-m", "agent.acp_server"],
            cwd=Path(__file__).resolve().parents[1],
            env={**os.environ, "OPENAI_API_KEY": "test", "OPENAI_BASE_URL": "http://127.0.0.1:1"},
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


if __name__ == "__main__":
    unittest.main()
