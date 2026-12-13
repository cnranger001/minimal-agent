"""Exercise memory in temporary projects, with all provider replies scripted."""

import io
import json
import sys
import unittest
from contextlib import chdir, redirect_stdout
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import AgentConfig, ChatSession, HookList, MemoryExtractor, MemoryManager, MemoryStore
from agent import build_default_registry, run
from agent.__main__ import main
from agent.config import GEMMA_4
from agent.memory_trace import Trace
from agent.memory_time import instant
from agent.types import AssistantTurn, ToolCall
from tests.scripted_client import ScriptedClient


GOAL = "My goal is to learn how to architect and design an AI agent, preferably in Python. How can you help me?"
EXPECTED = {"Learning goal": "learn how to architect and design an AI agent", "Programming language": "Python"}


def fact(key, value, evidence=None, action="set"):
    return dict(key=key, value=value, evidence=evidence or value, action=action)


class MemoryTests(unittest.TestCase):
    def setUp(self):
        project = TemporaryDirectory()
        self.addCleanup(project.cleanup)
        self.path = Path(project.name, "MEMORY.md")
        self.config = AgentConfig(memory_path=self.path, model="test", project_instructions="Private rule")
        self.manager = MemoryManager()
        self.addCleanup(self.manager.close)
        self.events = []
        self.trace = Trace(self.events.append)

    def notes(self):
        return MemoryStore(self.path).list_topics()

    def review(self, text, candidates=(), proposals=()):
        client = ScriptedClient([AssistantTurn(json.dumps(candidates))])
        return self.manager.review(self.path, text, list(proposals), MemoryExtractor(self.config, client), self.trace)

    def chat(self, client):
        return ChatSession(self.config, client, build_default_registry(), HookList(), self.manager)

    def test_empty_model_output_still_saves_goal_and_preference(self):
        client = ScriptedClient([AssistantTurn("I suggest a course in Chinese."), AssistantTurn("[]")])
        chat = self.chat(client)
        chat.ask(GOAL, self.trace)
        chat.last_review.result(timeout=5)
        self.assertEqual(self.notes(), EXPECTED)
        self.assertEqual(len(client.calls), 2)
        extraction = client.calls[-1]
        self.assertEqual(extraction["tools"], [])
        system, user = extraction["messages"]
        self.assertIn("MemoryExtractor", system.content)
        self.assertNotIn("Private rule", system.content)
        self.assertEqual(json.loads(user.content), {"message": GOAL, "existing_keys": []})
        self.assertEqual(len(chat.history), 2)
        self.assertEqual(len(list((self.path.parent / "memory").glob("*.md"))), 2)
        self.assertFalse((self.path.parent / "AGENTS.md").exists())
        finished = [e for e in self.events if e["status"] == "done"]
        self.assertEqual(finished[0]["method"], "MemoryStore.get_index")
        self.assertEqual(finished[-1]["method"], "MemoryManager.review")
        for event in finished:
            self.assertIn("input", event)
            self.assertIn("output", event)
            self.assertTrue(event["time"])
            self.assertGreaterEqual(event["ms"], 0)
            self.assertEqual([e["status"] for e in self.events if e.get("id") == event["id"]], ["running", "done"])

    def test_hallucinated_facts_and_direct_writes_share_validation(self):
        decisions = self.review(GOAL, [
            fact("Response language", "Chinese"), fact("Name", "Python"),
            fact("Occupation", "Python beginner", GOAL), fact("Programming language", "Python"),
            fact("../../escape", "Python"), {"key": "broken"},
        ], [fact("Course", "eight weeks", GOAL), fact("Learning goal", EXPECTED["Learning goal"])])
        self.assertEqual(self.notes(), EXPECTED)
        self.assertEqual(sum(d["action"] == "REJECT" for d in decisions), 6)
        self.assertEqual(sum(d["action"] == "NO_CHANGE" for d in decisions), 2)
        self.assertTrue(any(e.get("input", {}).get("source") == "memory_write" for e in self.events))

    def test_duplicate_correction_and_forget(self):
        self.review(GOAL)
        before = {p: p.stat().st_mtime_ns for p in self.path.parent.rglob("*.md")}
        self.assertEqual([d["action"] for d in self.review(GOAL)], ["NO_CHANGE", "NO_CHANGE"])
        self.assertEqual(before, {p: p.stat().st_mtime_ns for p in self.path.parent.rglob("*.md")})
        self.assertEqual(self.review("I now prefer TypeScript over Python.")[0]["action"], "SUPERSEDE")
        self.assertEqual(self.notes()["Programming language"], "TypeScript")
        self.review("Don't forget my programming language.")
        self.review("Remove TypeScript from my code.")
        self.assertEqual(self.notes()["Programming language"], "TypeScript")
        forget = "Forget my programming language, keep my learning goal."
        self.review(forget, [fact("Learning goal", "", forget, "delete")])
        self.assertEqual(self.notes(), {"Learning goal": EXPECTED["Learning goal"]})
        self.assertEqual(len(list((self.path.parent / "memory").glob("*.md"))), 1)
        self.review("What language do I prefer?", [fact("Programming language", "Python")])
        self.assertNotIn("Programming language", self.notes())

    def test_sensitive_optout_and_temporary_input_skip_extraction(self):
        for text in ("Don't remember this. I prefer Python.", "If I were a tutor I prefer Python.",
                     "For this task only I prefer Python.", "My API key is mock-personal-data.",
                     "假设我的目标是学习 Python。", "请不要保存我的目标是学编程。"):
            self.review(text, [fact("Programming language", "Python")])
            self.assertEqual(self.events[-1]["status"], "skipped")
        self.assertNotIn("MemoryExtractor.extract", str(self.events))
        self.assertNotIn("mock-personal-data", str(self.events))
        self.assertFalse(self.path.exists())

    def test_one_extraction_after_multiple_tool_loops(self):
        client = ScriptedClient([
            AssistantTurn(tool_calls=[ToolCall("a", "memory_read", {})]),
            AssistantTurn(tool_calls=[ToolCall("b", "memory_write", {"key": "city", "value": "上海"})]),
            AssistantTurn("Done"), AssistantTurn("\x60\x60\x60json\n[]\n\x60\x60\x60"),
        ])
        chat = self.chat(client)
        chat.ask("Remember my city is 上海.", self.trace)
        chat.last_review.result(timeout=5)
        self.assertEqual(self.notes(), {"city": "上海"})
        self.assertEqual(len(client.calls), 4)
        self.assertEqual(len(client.calls[-1]["messages"]), 2)
        self.assertTrue(any(e["method"] == "MemoryStore.read" for e in self.events))

    def test_cancellation_and_turn_cap_never_review(self):
        client = ScriptedClient([AssistantTurn("Done")])
        chat = self.chat(client)
        chat.ask(GOAL, self.trace, defer_review=True)
        self.assertIsNone(chat.last_review)
        self.config.max_turns = 0
        chat.ask(GOAL, self.trace)
        self.assertIsNone(chat.last_review)
        self.assertFalse(self.path.exists())

    def test_standalone_run_checks_proposals_before_persisting(self):
        client = ScriptedClient([
            AssistantTurn(tool_calls=[ToolCall("a", "memory_write", fact("Name", "Ada")),
                                      ToolCall("b", "memory_write", fact("Response language", "Chinese"))]),
            AssistantTurn("Hello"),
        ])
        store = MemoryStore(self.path)
        run("My name is Ada.", config=self.config, client=client, memory=store, registry=build_default_registry())
        self.assertEqual(self.notes(), {"Name": "Ada"})
        self.assertEqual(store.read()[0].value, "Ada")
        self.assertEqual(len(client.calls), 2)

    def test_extractor_supplies_new_facts_without_a_tool_call(self):
        self.review("My name is Ada. I live in Paris.", [fact("Name", "Ada"), fact("Location", "Paris")])
        self.assertEqual(self.notes(), {"Name": "Ada", "Location": "Paris"})
        self.review("我叫小明。", [fact("Name", "小明")])
        self.assertEqual(self.notes()["Name"], "小明")
        self.review("Forget my name.")
        self.review("Forget my location.")
        self.assertEqual(self.notes(), {})
        self.assertEqual(list(self.path.parent.glob("memory/*.md")), [])

    def test_quoted_prompts_and_negative_preferences(self):
        for text in ['Translate "I prefer Python" into French.', 'She said "I prefer Python."',
                     'I no longer prefer Python.', 'Do I prefer Python?', 'I might prefer Python.']:
            self.review(text, [fact("Programming language", "Python")])
        self.assertEqual(self.notes(), {})

    def test_existing_notes_do_not_authorize_unrelated_overwrites(self):
        store = MemoryStore(self.path)
        store.write("City", "Paris")
        store.write("Password", "mock-sensitive")
        self.review("I prefer Python.", [fact("City", "Python")])
        self.assertEqual(self.notes()["City"], "Paris")
        self.assertNotIn("mock-sensitive", str(self.events))
        self.review("Add to AGENTS.md that I prefer TypeScript.")
        self.assertEqual(self.notes()["Programming language"], "Python")

    def test_explicit_response_language_does_not_set_programming_language(self):
        self.review("Always answer me in Chinese.", [fact("Response language", "Chinese")])
        self.review("I prefer Python.")
        self.assertEqual(self.notes(), {"Response language": "Chinese", "Programming language": "Python"})
        self.review("Forget my programming language.")
        self.assertEqual(self.notes(), {"Response language": "Chinese"})

    def test_extractor_failure_keeps_reply_and_does_not_log_bad_body(self):
        client = ScriptedClient([AssistantTurn("All good."), AssistantTurn("not JSON. Private text.")])
        chat = self.chat(client)
        self.assertEqual(chat.ask(GOAL, self.trace), "All good.")
        chat.last_review.result(timeout=5)
        self.assertTrue(self.events[-1]["output"]["extractorFailed"])
        self.assertNotIn("Private text", str(self.events))
        self.assertEqual(self.notes(), EXPECTED)

    def test_legacy_previews_and_inline_values_stay_out_of_index(self):
        store = MemoryStore(self.path)
        store.write("City", "Oslo", description="Where to localize examples")
        self.assertIn("Where to localize examples", MemoryStore(self.path).get_index())
        body = self.path.read_text(encoding="utf8").replace("About: Where to localize examples", "Oslo")
        self.path.write_text(body + "\n## Hobby\nCycling\n", encoding="utf8")
        reopened = MemoryStore(self.path)
        self.assertEqual(reopened.get_index(), "## Memory topics\n- City\n- Hobby")
        self.assertEqual(reopened.read("City")[0].value, "Oslo")
        self.assertEqual(reopened.read("Hobby")[0].value, "Cycling")

    def test_topic_index_defers_all_reads_and_ignores_unknown_links(self):
        self.review(GOAL)
        store = MemoryStore(self.path, self.trace)
        with patch.object(store, "_note", wraps=store._note) as load:
            store.prepare("What time is it?")
            self.assertIn("Learning goal", store.index)
            self.assertNotIn(EXPECTED["Learning goal"], store.index)
            store.prepare("Plan a lesson.")
            load.assert_not_called()
            self.assertEqual(store.read("Learning goal")[0].value, EXPECTED["Learning goal"])
            self.assertEqual(load.call_count, 1)
        for i in range(7):
            store.write(f"Lesson {i}", "course")
        self.assertEqual(store.get_index().count("- Lesson "), 7)
        (self.path.parent / "other.md").write_text("unrelated contents", encoding="utf-8")
        with self.path.open("a", encoding="utf-8") as f:
            f.write("\n## Unsafe\n[Open topic](other.md)\n")
        self.assertNotIn("unrelated contents", MemoryStore(self.path).as_prompt_block())

    def test_queued_reviews_snapshot_model_and_keep_the_last_correction(self):
        started, release = Event(), Event()
        def respond(messages, tools, model):
            if tools:
                return AssistantTurn("Reply")
            if not started.is_set():
                started.set()
                release.wait(5)
            return AssistantTurn("[]")

        client = ScriptedClient(respond)
        chat = self.chat(client)
        try:
            self.assertEqual(chat.ask("I prefer Python."), "Reply")
            self.assertTrue(started.wait(3))
            self.assertFalse(chat.last_review.done())
            self.config.model = "different"
            self.assertEqual(chat.ask("I now prefer TypeScript."), "Reply")
            self.assertFalse(chat.last_review.done())
        finally:
            release.set()
        self.manager.close()
        self.assertEqual([c["model"] for c in client.calls if not c["tools"]], ["test", "different"])
        self.assertEqual(self.notes(), {"Programming language": "TypeScript"})

    def test_dream_consolidates_only_matching_topics_and_is_idempotent(self):
        store = MemoryStore(self.path)
        for key, value in [("Programming language", "Python"), ("Coding language", "python"),
                           ("Preferred programming language", "TypeScript"), ("City", "Paris")]:
            store.write(key, value)
        chat = self.chat(ScriptedClient([]))
        self.assertIn("Expired 1", chat.ask("/dream", self.trace))
        self.assertIn("Expired 0", chat.ask("/dream", self.trace))
        self.assertEqual(MemoryStore(self.path).timeline("Coding language")[0]["state"], "Duplicate")
        self.assertEqual(self.notes(), {"Programming language": "Python",
                                        "Preferred programming language": "TypeScript", "City": "Paris"})
        self.assertEqual(chat.history, [])

    def test_manual_review_uses_no_extra_model_and_checks_proposals(self):
        self.config.memory_model = "manual"
        client = ScriptedClient([
            AssistantTurn(tool_calls=[ToolCall("m", "memory_write", {"key": "Name", "value": "Pat"})]),
            AssistantTurn("Hello"), AssistantTurn("OK"),
        ])
        chat = self.chat(client)
        chat.ask("My name is Pat.")
        chat.ask(GOAL)
        self.assertEqual(self.notes(), {"Name": "Pat"})
        self.assertEqual(len(client.calls), 3)

    def test_cli_default_and_local_reviewer(self):
        cli = ScriptedClient([AssistantTurn("Reply"), AssistantTurn("[]")])
        with (chdir(self.path.parent), redirect_stdout(io.StringIO()),
              patch("sys.stdin", io.StringIO(GOAL + "\n/exit\n")),
              patch("agent.__main__.build_model_client", return_value=cli)):
            self.assertEqual(main([]), 0)
        self.assertEqual(self.notes(), EXPECTED)
        self.config.api_key = "cloud-credential"
        self.config.memory_model = GEMMA_4
        extractor = MemoryExtractor(self.config, cli)
        self.assertEqual(extractor.client.api_key, "")
        self.assertEqual(self.config.api_key, "cloud-credential")
        self.assertIn("127.0.0.1", extractor.client.base_url)

    def test_temporal_boundary_round_trip_and_historical_recall(self):
        store = MemoryStore(self.path, self.trace)
        key = "Programming language"
        first = "2024-12-01T09:01:02.123456+08:00"
        second = "2024-12-01T09:01:02.123457+08:00"
        store.write(key, "Python", valid_from=first, source='I prefer "Python".')
        store.write(key, "TypeScript", valid_from=second, source="I now prefer TypeScript.")
        reopened = MemoryStore(self.path)
        previous, current = reopened.versions(key)
        self.assertEqual(previous.source, 'I prefer "Python".')
        self.assertEqual(previous.valid_until, current.valid_from)
        self.assertEqual(reopened.read(key, as_of=first)[0].value, "Python")
        self.assertEqual(reopened.read(key, as_of=second)[0].value, "TypeScript")
        self.assertEqual(reopened.read(key, as_of="2024-11-30"), [])
        reopened.prepare(f"What language did I prefer as of {first}?")
        self.assertNotIn("Python", reopened.index)
        self.assertEqual(reopened.read(key, as_of=reopened._as_of)[0].value, "Python")
        self.assertNotIn("TypeScript", reopened.index)
        self.assertNotIn("Python", self.path.read_text(encoding="utf-8"))
        self.assertIn("Python", reopened.history_text(key))
        self.assertNotIn("Python", reopened.as_prompt_block(all_notes=True))
        events = [e for e in self.events if e["status"] == "done"]
        self.assertEqual([e["output"]["action"] for e in events], ["ADD", "EXPIRE", "SUPERSEDE"])

    def test_expire_preserves_history_and_explicit_forget_purges_all_versions(self):
        self.review("I prefer Python.")
        self.review("I now prefer TypeScript.")
        decisions = self.review("I no longer prefer TypeScript.")
        self.assertEqual(decisions[0]["action"], "EXPIRE")
        store = MemoryStore(self.path)
        self.assertEqual(store.read(), [])
        self.assertNotIn("TypeScript", store.get_index())
        self.assertEqual([r["state"] for r in store.timeline()], ["Expired", "Superseded"])
        self.assertEqual(store.as_prompt_block(all_notes=True), "")
        self.assertNotIn("TypeScript", self.path.read_text(encoding="utf-8"))
        self.review("Permanently delete all versions of my programming language.")
        self.assertEqual(MemoryStore(self.path).timeline(), [])
        self.assertEqual(list(self.path.parent.glob("memory/*.md")), [])

    def test_retraction_excluded_even_from_past_model_context(self):
        self.review("I prefer Python.")
        original = MemoryStore(self.path).versions("Programming language")[0]
        self.review("I never preferred Python.")
        store = MemoryStore(self.path)
        self.assertEqual(store.timeline()[0]["state"], "Retracted")
        self.assertEqual(store.read(as_of=original.valid_from), [])
        self.assertEqual(store.history_text(), "")

    def test_declared_window_and_scheduled_changes(self):
        self.review("I prefer Python.")
        self.review("I prefer TypeScript from 2090-02-01 until 2090-03-01.")
        store = MemoryStore(self.path)
        self.assertEqual([r["state"] for r in store.timeline()], ["Scheduled", "Active"])
        self.assertEqual(store.read()[0].value, "Python")
        self.assertEqual(store.read(as_of="2090-02-01")[0].value, "TypeScript")
        self.assertEqual(store.read(as_of="2090-03-01"), [])
        self.assertNotIn("TypeScript", store.as_prompt_block(all_notes=True))
        self.assertNotIn("TypeScript", store.history_text())
        self.assertEqual(self.review("I now prefer Rust.")[0]["action"], "REJECT")
        self.assertEqual(len(MemoryStore(self.path).timeline()), 2)

    def test_validate_expiry_including_dates_in_model_proposals(self):
        fact1 = fact("Location", "Paris", "I live in Paris until 2090-02-01.")
        fact1["valid_until"] = "2090-02-01"
        self.review(fact1["evidence"], [fact1])
        self.assertEqual(MemoryStore(self.path).versions("Location")[0].valid_until, instant("2090-02-01"))
        bad = dict(fact1, valid_until="2090-05-02", evidence="I live in Paris.")
        self.assertEqual(self.review("I live in Paris.", [bad])[0]["action"], "REJECT")
        self.assertEqual(self.review("I prefer Go until 2090-02-30.")[0]["action"], "REJECT")
        self.assertEqual(self.review("I prefer Go until next week.")[0]["action"], "REJECT")
        self.assertEqual(self.review("I prefer Go until 2090-02-01 from 2090-02-02.")[0]["action"], "REJECT")
        self.assertEqual(self.notes(), {"Location": "Paris"})

    def test_distinct_sentences_have_independent_validity(self):
        self.review("I prefer Python until 2090-03-01. My name is Ada.", [fact("Name", "Ada")])
        store = MemoryStore(self.path)
        self.assertEqual(store.versions("Programming language")[0].valid_until, instant("2090-03-01"))
        self.assertIsNone(store.versions("Name")[0].valid_until)

    def test_expiry_at_local_midnight_and_inclusive_through(self):
        self.review("I prefer Rust through 2090-03-01.")
        version = MemoryStore(self.path).versions("Programming language")[0]
        self.assertEqual(version.valid_until, instant("2090-03-02"))
        self.review("Expire my programming language on 2089-01-02.")
        store = MemoryStore(self.path)
        self.assertEqual(store.read(as_of="2089-01-01")[0].value, "Rust")
        self.assertEqual(store.read(as_of="2089-01-02"), [])

    def test_last_week_and_yesterday_for_same_topic(self):
        at = datetime.now(UTC)
        store = MemoryStore(self.path)
        store.write("Programming language", "Python", valid_from=at - timedelta(days=10))
        store.write("Programming language", "Go", valid_from=at - timedelta(days=2))
        for relative, expected in [("last week", "Python"), ("yesterday", "Go")]:
            store.prepare(f"Which programming language did I prefer {relative}?")
            self.assertEqual(store.read("Programming language", as_of=store._as_of)[0].value, expected)

    def test_legacy_topic_file_is_versioned_only_on_change(self):
        store = MemoryStore(self.path)
        store.write("City", "Paris")
        file = next(self.path.parent.glob("memory/*.md"))
        file.write_text("# City\n\nParis\n", encoding="utf-8")
        original = file.read_bytes()
        self.assertEqual(MemoryStore(self.path).list_topics(), {"City": "Paris"})
        self.assertEqual(file.read_bytes(), original)
        store.write("City", "Berlin")
        self.assertEqual([v.value for v in store.versions("City")], ["Paris", "Berlin"])
        self.assertIn("## Version 2", file.read_text(encoding="utf-8"))

    def test_history_tool_respects_the_user_time_scope(self):
        store = MemoryStore(self.path)
        store.write("Programming language", "Python", valid_from="2024-04-01")
        store.write("Programming language", "Rust", valid_from="2024-04-03")
        for query, expected in [
            ("Which programming language do I prefer?", "History requires a user request"),
            ("What programming language did I prefer on 2024-04-02?", "Programming language: Python"),
            ("Show my programming language history.", "Programming language: Rust"),
        ]:
            client = ScriptedClient([AssistantTurn(tool_calls=[
                ToolCall("h", "memory_read", {"key": "Programming language", "history": True}),
            ]), AssistantTurn("Done")])
            run(query, config=self.config, client=client, registry=build_default_registry())
            result = client.calls[-1]["messages"][-1].content
            self.assertIn(expected, result)
            if "on 2024" in query:
                self.assertNotIn("Rust", result)

    def test_expired_and_superseded_facts_stay_out_of_ordinary_requests(self):
        self.review("I prefer Python.")
        self.review("I now prefer Rust.")
        store = MemoryStore(self.path)
        for query in ["Tell me the history of Python.", "Which language do I prefer?"]:
            store.prepare(query)
            block = store.as_prompt_block()
            self.assertIn("Rust", block)
            self.assertNotIn("Python", block)
        self.review("Delete my programming language on 2090-02-01.")
        self.assertEqual(self.notes(), {"Programming language": "Rust"})


if __name__ == "__main__":
    unittest.main()
