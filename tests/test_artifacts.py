"""The ordinary suite never executes model code. Set AGENT_REAL_DOCKER=1 for integration."""

import base64
import io
import json
import os
import sys
import unittest
import zipfile
from concurrent.futures import CancelledError
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent import AgentConfig, build_default_registry, sandbox, visuals, run
from agent.artifacts import Workspace
from agent.config import GEMMA_4, GEMINI_CARBON
from agent.tools import ToolContext
from agent.types import AssistantTurn, ToolCall
from tests.scripted_client import ScriptedClient

PNG = b"\x89PNG\r\n\x1a\n"


def fixture(code, inputs, output, *, render="", **kwargs):
    output.mkdir()
    if render:
        (output / "slide-1.png").write_bytes(PNG)
        issues = ["Overflow"] if (inputs / render).read_bytes() == b"bad" else []
        (output / "report.json").write_text(json.dumps({"images": ["slide-1.png"], "issues": issues}))
    elif code == "error":
        return dict(exit_code=1, stdout="hello", stderr="SyntaxError")
    elif code == "site":
        (output / "index.html").write_text("<p>Hi</p>")
        (output / "assets").mkdir()
        (output / "assets/style.css").write_text("p{color:blue}")
    else:
        (output / "deck.pptx").write_text(code)
    return dict(exit_code=0, stdout="created", stderr="")


class Project(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"MINIMAL_AGENT_ARTIFACTS": root}))
        config = AgentConfig(project_instructions="", memory_path=None)
        self.ctx = ToolContext(config, None, None, None, 0, "parent")
        self.registry = build_default_registry()

    def call(self, name, path="deck.pptx", **params):
        args = params if name == "run_code" else {"path": path}
        return self.registry.call(self.ctx, name, args)


class Artifacts(Project):
    def setUp(self):
        super().setUp()
        self.execute = self.enterContext(patch("agent.sandbox.execute", side_effect=fixture))

    def test_guides_are_local_and_never_execute(self):
        for skill in ("html", "pptx"):
            guide = json.loads(self.call("run_code", skill=skill))
            self.assertIn("/workspace/output", guide["guide"])
        self.assertTrue(self.call("run_code", skill="../").failed)
        self.assertTrue(self.call("run_code", language="bash", code="whoami").failed)
        self.execute.assert_not_called()

    def test_versions_and_review_gate(self):
        self.call("run_code", code="bad")
        self.assertTrue(self.call("export_file").failed)
        self.assertTrue(self.call("render_file", "../deck.pptx").failed)
        first = self.call("render_file").artifact["id"]
        self.assertTrue(self.call("export_file").failed)
        self.assertIn("Overflow", self.call("review_visuals"))
        self.assertTrue(self.call("export_file").failed)
        result = self.call("run_code", code="good")
        self.assertIn("+good", result.artifact["diff"])
        self.assertTrue(self.call("export_file").failed)
        second = self.call("render_file").artifact["id"]
        self.assertNotEqual(first, second)
        review = json.loads(self.call("review_visuals"))
        self.assertFalse(review["visually_reviewed"])
        result = self.call("export_file")
        workspace = self.ctx.config.workspace
        self.assertEqual(Path(workspace.read(second)["path"]).read_text(), "good")
        self.assertEqual(result.artifact["filename"], "deck.pptx")
        self.assertEqual(base64.b64decode(workspace.read(first, 0)["png"]), PNG)
        self.assertEqual((workspace.root / "v001/generate.py").read_text(), "bad")
        with self.assertRaises(KeyError):
            Workspace("another").read(first, 0)
        with self.assertRaises(ValueError):
            workspace.read(first, -1)

    def test_errors_and_hard_cap(self):
        self.assertIn("SyntaxError", self.call("run_code", code="error"))
        for _ in range(3):
            self.call("run_code", code="bad")
            self.call("render_file")
            self.call("review_visuals")
        self.assertTrue(self.call("run_code", code="again").failed)
        result = json.loads(self.call("export_file"))
        self.assertTrue(result["success"])
        self.assertEqual(result["issues"], ["Overflow"])
        self.assertEqual(result["corrections_left"], 0)

    def test_edited_output_cannot_use_previous_review(self):
        self.call("run_code", code="one")
        self.call("render_file")
        self.call("review_visuals")
        (self.ctx.config.workspace.root / "v001/output/deck.pptx").write_text("edited")
        self.assertIn("changed", self.call("export_file"))

    def test_site_bundle(self):
        self.call("run_code", code="site")
        for tool in ["render_file", "review_visuals", "export_file"]:
            result = self.call(tool, "index.html")
            self.assertFalse(result.failed, result)
        path = self.ctx.config.workspace.read(result.artifact["id"])["path"]
        self.assertEqual(self.ctx.config.workspace.read(result.artifact["id"], source="assets/style.css"),
                         {"source": "p{color:blue}"})
        with self.assertRaises(KeyError):
            self.ctx.config.workspace.read(result.artifact["id"], source="../generate.py")
        with zipfile.ZipFile(path) as z:
            self.assertEqual(set(z.namelist()), {"index.html", "assets/style.css"})

    def test_vision_is_opt_in_and_cached(self):
        self.call("run_code", code="ok")
        self.call("render_file")
        with patch("agent.visuals._batch", return_value={"issues": ["Slide 1"]}) as batch:
            self.call("review_visuals")
            batch.assert_not_called()
            self.ctx.config.vision_model = GEMMA_4
            for _ in range(2):
                self.assertIn("Slide 1", self.call("review_visuals"))
            batch.assert_called_once()
            self.assertEqual(batch.call_args.args[0], GEMMA_4)
            self.assertTrue(self.call("export_file").failed)

    def test_vision_uses_separate_endpoints_and_only_images(self):
        file = Path(os.environ["MINIMAL_AGENT_ARTIFACTS"]) / "x.png"
        file.write_bytes(PNG)
        text = '{"issues":[]}'
        for model, response in [
            (GEMMA_4, {"choices": [{"message": {"content": text}}]}),
            (GEMINI_CARBON, {"candidates": [{"content": {"parts": [{"text": text}]}}]}),
        ]:
            with patch("urllib.request.build_opener") as build, patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}):
                opened = build.return_value.open
                opened.return_value = io.BytesIO(json.dumps(response).encode())
                review = visuals.inspect(model, [file], lambda: None)
                self.assertTrue(review["reviewed"])
                request = opened.call_args.args[0]
                self.assertIn(base64.b64encode(PNG), request.data)
                self.assertNotIn(b"fake-key", request.data)
                self.assertEqual(request.get_header("X-goog-api-key"), "fake-key" if model == GEMINI_CARBON else None)
                self.assertIn("127.0.0.1" if model == GEMMA_4 else "googleapis.com", request.host)

    def test_feedback_returns_to_chat_model(self):
        calls = [("run_code", {"code": "bad"}), ("render_file", {"path": "deck.pptx"}),
                 ("review_visuals", {"path": "deck.pptx"}), ("run_code", {"code": "fixed"}),
                 ("render_file", {"path": "deck.pptx"}), ("review_visuals", {"path": "deck.pptx"}),
                 ("export_file", {"path": "deck.pptx"})]
        client = ScriptedClient([AssistantTurn(tool_calls=[ToolCall(str(i), name, args)])
                                 for i, (name, args) in enumerate(calls)] + [AssistantTurn("Ready")])
        run("Build a deck", config=self.ctx.config, registry=self.registry, client=client)
        self.assertIn("Overflow", client.calls[3]["messages"][-1].content)
        self.assertIn("deck.pptx", client.calls[-1]["messages"][-1].content)


class Runner(Project):
    def test_restricted_container_and_cancellation(self):
        root = Path(os.environ["MINIMAL_AGENT_ARTIFACTS"])
        with patch("subprocess.Popen") as popen, patch("subprocess.run") as remove:
            popen.return_value.poll.return_value = None
            checks = iter([None, CancelledError()])
            def check():
                if error := next(checks):
                    raise error
            with self.assertRaises(CancelledError):
                sandbox.execute("private code", root / "in", root / "out", check=check)
            args = popen.call_args.args[0]
            self.assertTrue({"--read-only", "--network=none", "--cap-drop=ALL", "--user=10001:10001"} <= set(args))
            self.assertNotIn("private code", str(args))
            self.assertNotIn("API_KEY", str(args))
            self.assertEqual(remove.call_args.args[0][-1], args[args.index("--name") + 1])

    @unittest.skipUnless(os.getenv("AGENT_REAL_DOCKER"), "requires the worker image")
    def test_docker_pptx_and_html(self):
        result = self.call("run_code", code="""
import os
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches
import matplotlib.pyplot as plt
from io import BytesIO
assert os.getuid() != 0 and 'GEMINI_API_KEY' not in os.environ
out = Path('/workspace/output')
deck = Presentation()
slide = deck.slides.add_slide(deck.slide_layouts[5])
slide.shapes.title.text = 'Two observations'
chart = BytesIO()
plt.bar(['Mon','Tue'], [2,3])
plt.savefig(chart, format='png')
slide.shapes.add_picture(chart, Inches(1), Inches(2), width=Inches(5))
deck.save(out / 'deck.pptx')
(out / 'index.html').write_text('<!doctype html><title>Test</title><h1>Two observations</h1>')
""")
        self.assertFalse(result.failed, result)
        for path, count in [("deck.pptx", 1), ("index.html", 2)]:
            for name in ["render_file", "review_visuals", "export_file"]:
                result = self.call(name, path)
                self.assertFalse(result.failed, result)
                self.assertEqual(len(result.artifact["pages"]), count)
            workspace = self.ctx.config.workspace
            self.assertTrue(base64.b64decode(workspace.read(result.artifact["id"], 0)["png"]).startswith(PNG))
            self.assertTrue(Path(workspace.read(result.artifact["id"])["path"]).exists())


if __name__ == "__main__":
    unittest.main()
