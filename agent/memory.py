"""A Markdown index, one file per new topic and support for old inline notes."""

from __future__ import annotations

import hashlib
import re
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from agent.config import DEFAULT_MEMORY_PATH
from agent.memory_trace import SECRET, Trace
from agent.memory_time import Version, historical_query, instant, markdown, now, parse_versions, stamp
from agent.tools import ToolContext, ToolRegistry


_lock = threading.RLock()
_descriptions = {
    "Learning goal": "Skills the user wants to develop",
    "Programming language": "Language to use for code examples",
    "Response language": "Language to use in replies",
    "Learning style": "How the user likes to learn",
}


def _topic(key: str) -> str:
    slug = re.sub("[^a-z0-9]+", "-", key.lower()).strip("-")[:36] or "note"
    digest = hashlib.sha256(key.encode()).hexdigest()[:10]
    return f"memory/{slug}-{digest}.md"


def _save(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as f:
        tmp = Path(f.name)
        f.write(text)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


@dataclass
class MemoryNote:
    key: str
    value: str


class MemoryStore:
    """Read the index first. Open topic files only when their contents are needed."""

    def __init__(self, path: Path | None = DEFAULT_MEMORY_PATH, trace: Trace | None = None) -> None:
        self.path = path
        self.trace = trace or Trace()
        self.proposals: list[dict] = []
        self._intro = ""
        self._notes: dict[str, MemoryNote] = {}
        self._linked: dict[str, str] = {}
        self._temporary: dict[str, list[Version]] = {}
        self.index = ""
        self._as_of: datetime | None = None
        self._history = False
        self.refresh()

    def refresh(self):
        with _lock:
            self._load()
            self.index = ""
            self._as_of = None
            self._history = False

    def _load(self) -> None:
        if self.path is None:
            return
        text = self.path.read_text(encoding="utf-8-sig") if self.path.exists() else ""
        intro, *sections = re.split(r"^## ", text, flags=re.MULTILINE)
        self._intro = intro.rstrip("\n")
        self._notes.clear()
        self._linked.clear()
        for section in sections:
            heading, _, body = section.partition("\n")
            key = heading.strip()
            value = body.strip("\n")
            # Only follow links that we generate ourselves, never user-supplied paths.
            link, _, preview = value.partition(" · ")
            if link == f"[Open topic]({_topic(key)})":
                topic = self.path.parent / _topic(key)
                if not topic.is_file() or topic.is_symlink() or not self._is_local(topic):
                    continue
                self._linked[key] = value
                # Older previews contained values. Only reuse explicit descriptions.
                value = preview.removeprefix("About: ") if preview.startswith("About: ") else ""
            self._notes[key] = MemoryNote(key, value)

    def _is_local(self, topic: Path) -> bool:
        return topic.parent.resolve() == self.path.parent.resolve() / "memory"

    def versions(self, key: str) -> list[Version]:
        """All saved versions, oldest first. Normal reads use _note instead."""
        if key not in self._notes:
            return []
        if self.path is None:
            return self._temporary.get(key, [])
        if key not in self._linked:
            return [Version(self._notes[key].value, datetime.fromtimestamp(self.path.stat().st_mtime, UTC),
                            source="Legacy inline note (file timestamp)")]
        topic = self.path.parent / _topic(key)
        if not self._is_local(topic) or topic.is_symlink() or not topic.is_file():
            return []
        body = topic.read_text(encoding="utf-8-sig").removeprefix(f"# {key}\n\n").strip()
        return parse_versions(body, datetime.fromtimestamp(topic.stat().st_mtime, UTC))

    def _note(self, key: str, at: datetime | None = None) -> MemoryNote | None:
        when = at or now()
        for version in reversed(self.versions(key)):
            if version.active(when):
                return MemoryNote(key, version.value)
        return None

    def timeline(self, key: str | None = None) -> list[dict]:
        at = now()
        return [dict(key=k, version=i, state=v.state(at), **v.fields())
                for k in ([key] if key else self._notes)
                for i, v in reversed(list(enumerate(self.versions(k), 1)))]

    def list_topics(self) -> dict[str, str]:
        end = self.trace.start("MemoryStore.list_topics", {"index": self.path.name if self.path else "temporary"})
        notes = {n.key: n.value for n in self.read()}
        end({"topics": notes, "count": len(notes)})
        return notes

    def _save_topic(self, key: str, versions: list[Version], description: str = ""):
        """Publish the entire timeline in one atomic replacement, including any closed version."""
        if self.path:
            topic = self.path.parent / _topic(key)
            if not self._is_local(topic) or topic.is_symlink():
                raise OSError("Topic must be inside the workspace.")
        if versions:
            if not description and key in self._linked:
                description = self._notes[key].value
            if (not isinstance(description, str) or SECRET.search(description)
                    or any(v.value.casefold() in description.casefold() for v in versions)):
                description = ""
            label = _descriptions.get(key, " ".join(description.split())[:96])
            self._notes[key] = MemoryNote(key, label)
            self._linked[key] = f"[Open topic]({_topic(key)})" + (" · About: " + label if label else "")
            if self.path:
                _save(topic, markdown(key, versions))
            else:
                self._temporary[key] = versions
        else:
            self._notes.pop(key, None)
            linked = self._linked.pop(key, None)
            self._temporary.pop(key, None)
            if self.path and linked:
                topic.unlink(missing_ok=True)
        if self.path:
            sections = [self._intro or "# Memory"]
            for name, note in self._notes.items():
                sections.append(f"## {name}\n{self._linked.get(name, note.value)}")
            _save(self.path, "\n\n".join(sections) + "\n")

    def write(self, key: str, value: str, *, valid_from=None, valid_until=None, source: str = "",
              description: str = "") -> MemoryNote:
        key, value = key.strip(), value.strip("\n")
        start = instant(valid_from) if valid_from else now()
        until = instant(valid_until) if valid_until else None
        if until and until <= start:
            raise ValueError("The end must be later than the start.")
        with _lock:
            self._load()
            versions = self.versions(key)
            previous = versions[-1] if versions else None
            if previous and start < previous.valid_from:
                raise ValueError("An earlier version cannot replace a later one.")
            old = previous if previous and previous.active(start) else None
            if old and old.value == value and (not until or old.valid_until == until):
                return MemoryNote(key, value)
            item = Version(value, start, until, source, "Expired" if until else "")
            action = "SUPERSEDE" if old else "ADD"
            change = self.trace.start("MemoryStore.write", {
                "key": key, "before": old.value if old else None, **item.fields(),
            })
            close = None
            if old:
                close = self.trace.start("MemoryStore.expire", {"key": key, "version": len(versions),
                                         "value": old.value, "valid_until": stamp(start), "reason": "Superseded"})
                old.valid_until, old.reason = start, "Superseded"
            versions.append(item)
            try:
                self._save_topic(key, versions, description)
            except OSError as exc:
                if close:
                    close({"error": type(exc).__name__}, "failed")
                change({"error": type(exc).__name__}, "failed")
                raise
            if close:
                close({"action": "EXPIRE", "key": key, "valid_until": stamp(start)})
            change({"action": action, "key": key, "file": _topic(key) if self.path else "temporary",
                    "version": len(versions), "after": value, "valid_from": stamp(start),
                    "valid_until": stamp(until)})
            return MemoryNote(key, value)

    def expire(self, key: str, at=None, reason: str = "Expired") -> str:
        when = instant(at) if at else now()
        with _lock:
            self._load()
            versions = self.versions(key)
            current = next((v for v in reversed(versions) if v.active(when)), None)
            if not current:
                return "NO_CHANGE"
            finish = self.trace.start("MemoryStore.expire", {"key": key, "value": current.value,
                                      "valid_until": stamp(when), "reason": reason})
            current.valid_until, current.reason = when, reason
            try:
                self._save_topic(key, versions)
            except OSError as exc:
                finish({"error": type(exc).__name__}, "failed")
                raise
            finish({"action": "EXPIRE", "key": key, "valid_until": stamp(when), "reason": reason})
            return "EXPIRE"

    def delete(self, key: str) -> str:
        """Permanent deletion is reserved for a direct user request."""
        with _lock:
            self._load()
            if key not in self._notes:
                return "NO_CHANGE"
            count = len(self.versions(key))
            finish = self.trace.start("MemoryStore.delete", {"key": key, "versions": count})
            try:
                self._save_topic(key, [])
            except OSError as exc:
                finish({"error": type(exc).__name__}, "failed")
                raise
            finish({"action": "DELETE", "key": key, "versionsRemoved": count})
            return "DELETE"

    def prepare(self, query: str) -> None:
        """Python enforces the time scope. The chat model chooses the topics."""
        self._as_of, self._history = historical_query(query, now())
        self.index = self.get_index()

    def get_index(self) -> str:
        end = self.trace.start("MemoryStore.get_index", {
            "as_of": stamp(self._as_of), "history": self._history, "index": self.path.name if self.path else None,
        })
        lines = []
        for key, note in self._notes.items():
            label = note.value if key in self._linked else ""
            label = label or _descriptions.get(key, "")
            if not SECRET.search(key + " " + label):
                lines.append(f"- {key}" + (" — " + label if label else ""))
        block = "## Memory topics\n" + "\n".join(lines) if lines else ""
        end({"context": block, "available": len(lines)})
        return block

    def read(self, key: str | None = None, *, as_of=None) -> list[MemoryNote]:
        when = instant(as_of) if as_of else now()
        keys = [key] if key is not None else self._notes
        return [note for k in keys if (note := self._note(k, when))]

    def as_prompt_block(self, *, all_notes: bool = False) -> str:
        keys = self._notes
        sections = []
        for key in keys:
            if self._history and not all_notes:
                lines = self.history_text(key)
                if lines:
                    sections.append(f"## {key}\n{lines}")
            elif note := self._note(key, None if all_notes else self._as_of):
                sections.append(f"## {key}\n{note.value}")
        if not sections:
            return self._intro if self._intro != "# Memory" else ""
        heading = self._intro or "# Memory"
        if not all_notes and self._as_of:
            heading = f"# Historical memory as of {stamp(self._as_of)}"
        elif not all_notes and self._history:
            heading = "# Memory history (check dates before use)"
        return "\n\n".join([heading, *sections])

    def history_text(self, key: str | None = None) -> str:
        return "\n".join(f"{row['key']}: {row['value']} ({row['valid_from']} to {row['valid_until'] or 'open'})"
                         for row in self.timeline(key) if row["state"] not in ("Retracted", "Scheduled"))


def register_memory_tools(registry: ToolRegistry) -> None:
    registry.register(
        name="memory_write",
        description="Propose one personal fact from the latest user message for review after the reply.",
        parameters={
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "One topic, e.g. Learning goal or Programming language."},
                "value": {"type": "string", "description": "Literal user words, empty for expire or delete."},
                "evidence": {"type": "string", "description": "Exact supporting quote from this user message."},
                "action": {"type": "string", "enum": ["set", "expire", "delete"]},
                "valid_from": {"type": "string", "description": "Only a literal ISO start date from the user."},
                "valid_until": {"type": "string", "description": "Only a literal ISO end date from the user."},
            },
            "required": ["key", "value"],
            "additionalProperties": False,
        },
        handler=_memory_write,
    )
    registry.register(
        name="memory_read",
        description="Read one exact key from Memory topics. Use as_of or history only for a historical question.",
        parameters={
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "Exact topic name."},
                "as_of": {"type": "string", "description": "ISO date or timestamp for a past lookup."},
                "history": {"type": "boolean", "description": "Show the topic's history on request."},
            },
            "required": ["key"],
            "additionalProperties": False,
        },
        handler=_memory_read,
    )


def _memory_write(ctx: ToolContext, key: str, value: str, evidence: str = "", action: str = "set",
                  valid_from: str | None = None, valid_until: str | None = None) -> str:
    if ctx.memory.path is None:
        if action == "expire":
            return ctx.memory.expire(key)
        if action == "delete":
            return ctx.memory.delete(key)
        note = ctx.memory.write(key, value, valid_from=valid_from, valid_until=valid_until)
        return f"temporary {note.key}={note.value}"
    proposal = {"key": key, "value": value, "evidence": evidence or value, "action": action}
    if valid_from:
        proposal["valid_from"] = valid_from
    if valid_until:
        proposal["valid_until"] = valid_until
    ctx.memory.proposals.append(proposal)
    return "Proposed for review after the reply. Do not claim it has been saved."


def _memory_read(ctx: ToolContext, key: str | None = None, as_of: str | None = None, history: bool = False) -> str:
    end = ctx.memory.trace.start("MemoryStore.read", {"key": key, "as_of": as_of, "history": history})
    # A tool call cannot broaden a current lookup to include historical notes.
    if not key and ctx.memory.path is not None:
        text = ctx.memory.get_index() or "No saved topics."
    elif ctx.memory._as_of:
        notes = ctx.memory.read(key, as_of=ctx.memory._as_of)
        text = "\n".join(f"{n.key}: {n.value}" for n in notes)
    elif (history or as_of) and not ctx.memory._history:
        text = "History requires a user request for past memories."
    elif history:
        text = ctx.memory.history_text(key)
    elif key is None and not as_of:
        text = ctx.memory.as_prompt_block(all_notes=True)
    else:
        try:
            text = "\n".join(f"{n.key}: {n.value}" for n in ctx.memory.read(key, as_of=as_of))
        except ValueError:
            text = "Use an ISO date or timestamp for as_of."
    text = text or "No matching memory in the requested time period."
    end({"notes": text})
    return text
