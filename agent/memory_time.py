"""Time boundaries and the on-disk Markdown format for one topic."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta


def now() -> datetime:
    return datetime.now(UTC)


def instant(value: str | datetime) -> datetime:
    """Offset-free dates and timestamps refer to the user's local clock."""
    when = datetime.fromisoformat(value) if isinstance(value, str) else value
    return when.astimezone(UTC)


def stamp(when: datetime | None) -> str | None:
    return instant(when).isoformat() if when else None


@dataclass
class Version:
    value: str
    valid_from: datetime
    valid_until: datetime | None = None
    source: str = ""
    reason: str = ""

    def active(self, at: datetime) -> bool:
        return self.reason != "Retracted" and self.valid_from <= at and (
            self.valid_until is None or at < self.valid_until
        )

    def state(self, at: datetime) -> str:
        if self.reason == "Retracted":
            return "Retracted"
        if self.valid_from > at:
            return "Scheduled"
        return "Active" if self.active(at) else self.reason or "Expired"

    def fields(self) -> dict:
        return dict(value=self.value, valid_from=stamp(self.valid_from), valid_until=stamp(self.valid_until),
                    source=self.source, reason=self.reason)


def markdown(key: str, versions: list[Version]) -> str:
    sections = [f"# {key}"]
    for number, item in reversed(list(enumerate(versions, start=1))):
        lines = [f"## Version {number}"]
        for field, value in item.fields().items():
            label = field.replace("_", " ").capitalize()
            # One JSON scalar per line keeps quotes and multi-line notes unambiguous.
            lines.append(f"- {label}: {json.dumps(value, ensure_ascii=False)}")
        sections.append("\n".join(lines))
    return "\n\n".join(sections) + "\n"


def parse_versions(body: str, modified: datetime) -> list[Version]:
    """A plain legacy file remains untouched until an actual edit."""
    if not re.match(r"^## Version \d+\n- Value: ", body):
        return [Version(body, modified, source="Legacy note (file timestamp)")]
    versions = []
    for block in re.split(r"^## Version \d+\n", body, flags=re.MULTILINE)[1:]:
        fields = {}
        for line in block.strip().split("\n"):
            name, raw = line.removeprefix("- ").split(": ", 1)
            fields[name.lower().replace(" ", "_")] = json.loads(raw)
        fields["valid_from"] = instant(fields["valid_from"])
        if fields["valid_until"]:
            fields["valid_until"] = instant(fields["valid_until"])
        versions.append(Version(**fields))
    return list(reversed(versions))


_date = r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})?)?"


def bounds(text: str) -> dict[str, str]:
    """Only literal dates attached to a validity phrase may change the interval."""
    result = {}
    start = re.search(rf"(?i)(?:\b(?:from|starting|since|effective(?: on)?)\s+|从\s*)({_date})", text)
    end = re.search(rf"(?i)(?:\b(?:until|till|through|expires?(?: on)?)\s+|(?:截至|直到|至)\s*)({_date})", text)
    if start:
        result["valid_from"] = start[1]
    if end:
        result["valid_until"] = end[1]
    return result


def statement(text: str, fact: dict) -> str:
    """A date in a different sentence must not change this fact."""
    parts = re.split(r"(?:[!?。！？;\n]|\.(?=\s|$))\s*", text)
    matches = [part for part in parts if fact["value"] in part]
    return matches[0] if len(matches) == 1 else fact["evidence"]


def interval(text: str, fact: dict, at: datetime) -> tuple[datetime, datetime | None]:
    clause = statement(text, fact)
    dates = bounds(clause)
    if not dates.get("valid_until") and re.search(r"(?i)\b(?:until|till|through)\b|截至|直到", clause):
        raise ValueError("Use an explicit ISO date for the end of this fact.")
    for name in ("valid_from", "valid_until"):
        if fact.get(name) is not None and fact[name] != dates.get(name):
            raise ValueError("Date is not supported by the user message.")
    start = instant(dates["valid_from"]) if "valid_from" in dates else at
    end = instant(dates["valid_until"]) if "valid_until" in dates else None
    if end and re.search(r"(?i)\bthrough\s+", clause) and len(dates["valid_until"]) == 10:
        end = instant(datetime.fromisoformat(dates["valid_until"]) + timedelta(days=1))
    if end and end <= start:
        raise ValueError("The end must be later than the start.")
    return start, end


def historical_query(text: str, at: datetime) -> tuple[datetime | None, bool]:
    """Only recall the past when requested. Never treat a dated preference as a lookup."""
    if not re.search(r"(?i)\b(what|which|where|did I|was my|show|recall|history|as of|look up|tell me|list)\b|什么|哪|历史|以前", text):
        return None, False
    date = re.search(rf"(?i)(?:\b(?:as of|on|at)\s+|在\s*)({_date})", text)
    if date:
        try:
            return instant(date[1]), False
        except ValueError:
            return None, False
    if re.search(r"(?i)\blast week\b|上周", text):
        return at - timedelta(days=7), False
    if re.search(r"(?i)\byesterday\b|昨天", text):
        return at - timedelta(days=1), False
    historical = re.search(r"(?i)\b(previously|previous|before|used to|history|past preferences)\b|历史|以前", text)
    personal = re.search(r"(?i)\b(my|did I|was I|saved|memory|memories)\b|我|记忆", text)
    return None, bool(historical and personal)
