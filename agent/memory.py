"""Each level-two Markdown heading names a note in MEMORY.md."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from agent.config import DEFAULT_MEMORY_PATH
from agent.tools import ToolContext, ToolRegistry


@dataclass
class MemoryNote:
    key: str
    value: str


class MemoryStore:
    """Load user notes at startup. Pass None for a temporary store."""

    def __init__(self, path: Path | None = DEFAULT_MEMORY_PATH) -> None:
        self._path = path
        self._intro = ""
        self._notes: dict[str, MemoryNote] = {}
        self._load()

    def _load(self) -> None:
        if self._path is None:
            return
        text = self._path.read_text(encoding="utf-8-sig") if self._path.exists() else ""
        intro, *sections = re.split(r"^## ", text, flags=re.MULTILINE)
        self._intro = intro.rstrip("\n")
        self._notes.clear()
        for section in sections:
            heading, _, body = section.partition("\n")
            key = heading.strip()
            self._notes[key] = MemoryNote(key, body.strip("\n"))

    def write(self, key: str, value: str) -> MemoryNote:
        # Keep edits made by hand to other sections while the chat was open.
        self._load()
        note = MemoryNote(key.strip(), value.strip("\n"))
        self._notes[note.key] = note
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(self.as_prompt_block() + "\n", encoding="utf-8")
        return note

    def read(self, key: str | None = None) -> list[MemoryNote]:
        if key is None:
            return list(self._notes.values())
        return [self._notes[key]] if key in self._notes else []

    def as_prompt_block(self) -> str:
        if not self._notes:
            return self._intro
        sections = [self._intro or "# Memory"]
        for note in self._notes.values():
            sections.append(f"## {note.key}\n{note.value}")
        return "\n\n".join(sections)


def register_memory_tools(registry: ToolRegistry) -> None:
    registry.register(
        name="memory_write",
        description="Save user-provided notes in one Markdown section. Reuse an existing heading when relevant.",
        parameters={
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "Heading without ##, e.g. User Preferences."},
                "value": {
                    "type": "string",
                    "description": "Full section body, including existing points to keep. "
                    "Use bullets or ### subheadings.",
                },
            },
            "required": ["key", "value"],
            "additionalProperties": False,
        },
        handler=_memory_write,
    )
    registry.register(
        name="memory_read",
        description="Read one note by key, or all notes if key is omitted.",
        parameters={
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "Note to read. Omit to list all notes."},
            },
            "additionalProperties": False,
        },
        handler=_memory_read,
    )


def _memory_write(ctx: ToolContext, key: str, value: str) -> str:
    note = ctx.memory.write(key, value)
    return f"wrote {note.key}={note.value}"


def _memory_read(ctx: ToolContext, key: str | None = None) -> str:
    if key is None:
        return ctx.memory.as_prompt_block()
    notes = ctx.memory.read(key)
    return "\n".join(f"{n.key}: {n.value}" for n in notes)
