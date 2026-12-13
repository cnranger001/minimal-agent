"""Review each successful parent message once, in order, outside the chat loop."""

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agent.memory import MemoryStore
from agent.memory_extractor import MemoryExtractor
from agent.memory_trace import SECRET, Trace
from agent.memory_time import instant, interval, now, stamp, statement


_skip = re.compile(
    r"(?i)\b(?:do not|don['’]t|never)\s+(?:save|remember|store|record|retain|memorize|forget|delete|remove|erase)"
    r"|\b(?:off the record|hypothetically|suppose|pretend|imagine that|for this (?:example|task|chat|one)|"
    r"just this once|this time|one[- ]off|only for this|if I|for example|sample prompt|don't add to memory|"
    r"do not add to memory|temporary|quoted text|do not keep|don't keep|just for today|"
    r"i (?:used to|might) prefer|translat(?:e|ing)|"
    r"(?:example|test) (?:message|input|prompt)|(?:they|she|he) said|AGENTS\.md|project instructions)\b"
    r"|不要记|别记|不要保存|别保存|不要忘|别忘|假设|假如|仅这次|只限这次|仅本次"
)
_forget = re.compile(
    r"(?i)^(?:(?:can|could|would) you )?(?:please[ ,]+)?(?:permanently )?(?:forget|delete|remove|erase)\s+"
    r"|^请?(?:永久)?(?:忘掉|忘记|删除)"
)
_expire = re.compile(
    r"(?i)^(?:please )?(?:expire|stop using|I (?:no longer|don['’]t|do not) (?:prefer|use|like|live in))\s+"
    r"|^请?(?:我不再(?:喜欢|偏好|使用)|停用|过期)"
)
_retract = re.compile(r"(?i)^(?:I never (?:preferred|used|liked)|retract)\s+|^我从未喜欢")
_explicit = re.compile(
    r"(?i)\b(?:(?:my|our) [\w -]{1,48} (?:is|are|was|keeps?|uses?)|"
    r"(?:I|we)(?: now| usually| always)? (?:am|prefer|like|love|want to learn|live|work|use|study|chose|decided)|"
    r"remember|call me|always|from now on|save (?:my|this|that)|keep showing)\b"
    r"|我(?:的|叫|是|喜欢|更喜欢|偏好|想学|在|住在|们)|记住|以后|首选"
)
_aliases = {
    "learning goals": "Learning goal", "learning goal": "Learning goal", "goal": "Learning goal",
    "preferred programming language": "Programming language", "programming language": "Programming language",
    "coding language": "Programming language", "response language": "Response language",
    "learning style": "Learning style", "preference": "Preference", "decision": "Decision",
    "reference": "Reference", "location": "Location", "name": "Name", "occupation": "Occupation",
}
_languages = re.compile(r"(?i)\b(?:python|typescript|javascript|java|rust|golang|ruby|swift|kotlin|scala|go|c\+\+|c#)(?!\w)")


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split()).strip(" .。!")


def _topic_key(key: str) -> str:
    return _aliases.get(_normalize(key), key.strip())


def _rules(text: str, notes: dict[str, str]) -> list[dict]:
    """Catch an explicit learning goal or programming preference even if the model misses it."""
    if _forget.search(text) or _expire.search(text) or _retract.search(text):
        targets = [k for k, v in notes.items() if _target(k, v, text)]
        action = "delete" if _forget.search(text) else "expire"
        return [dict(key=k, value="", evidence=text, action=action) for k in targets]
    facts = []
    goal = re.search(r"(?i)(?:\bmy (?:learning )?goal is (?:to )?|我的目标是)([^,.?!，。！？\n]+)", text)
    if goal and re.search(r"(?i)learn|study|understand|master|学|掌握", goal[1]):
        facts.append(dict(key="Learning goal", value=goal[1].strip(), evidence=goal[0], action="set"))
    preference = re.search(r"(?i)(?:\bI (?:now )?prefer |preferably (?:in |using )?|更喜欢|偏好|最好用|首选)\s*(\S+)", text)
    if preference and (language := _languages.match(preference[1])):
        facts.append(dict(key="Programming language", value=language[0], evidence=preference[0], action="set"))
    return facts


def _target(key: str, value: str, text: str) -> bool:
    """A deletion must identify an existing topic or its current value."""
    request = _expire.sub("", _retract.sub("", _forget.sub("", text.casefold())))
    request = re.split(r"[,;!?，。！？]|\b(?:but|keep|except)\b|保留", request, maxsplit=1)[0]
    request = re.sub(r"^(?:my |the |that i prefer |我的|我喜欢)", "", request.strip())
    request = re.sub(r"^(?:all versions of (?:my )?|all history of (?:my )?)", "", request)
    if _expire.search(text):
        request = re.sub(r" (?:on|at|until) \d{4}-\d{2}-\d{2}(?:t[\d:+.z-]+)?\.?$", "", request)
    request = re.sub(r" from (?:your |my )?memory$", "", request.rstrip(" ."))
    phrases = {"Programming language": ("coding language", "编程语言", "language preference"),
               "Learning goal": ("学习目标", "study goal"), "Response language": ("回复语言",)}
    names = (key, value, _topic_key(key), *phrases.get(_topic_key(key), ()))
    return any(request in (term.casefold(), term.casefold() + " preference", term.casefold() + "的偏好")
               for term in names if term)


def _decide(fact: dict, text: str, notes: dict[str, str]) -> dict:
    """Validate the source and the target separately. Never persist a model paraphrase."""
    key, value, evidence, action = (fact.get(k) for k in ("key", "value", "evidence", "action"))

    def reject(reason):
        return {"action": "REJECT", "reason": reason}

    if not all(isinstance(x, str) for x in (key, value, evidence, action)):
        return reject("Expected key, value, evidence and action as strings.")
    if not re.fullmatch(r"[\w][\w /-]{0,59}", key) or SECRET.search(key):
        return reject("Invalid topic name.")
    if not evidence.strip() or evidence not in text:
        return reject("Evidence is absent from this user message.")
    key = _topic_key(key)
    matches = [k for k in notes if _topic_key(k).casefold() == key.casefold()]
    if action == "delete" and fact["key"] in matches:
        matches = [fact["key"]]
    if len(matches) > 1:
        return reject("Several saved topics match. Resolve the conflict before changing them.")
    key = matches[0] if matches else key
    if action in ("delete", "expire"):
        requested = _forget.search(text) if action == "delete" else _expire.search(text) or _retract.search(text)
        if not requested or key not in notes or not _target(key, notes[key], text):
            return reject("No explicit request to remove or expire this saved topic.")
        if "\n" in notes[key] or sum(_target(k, v, text) for k, v in notes.items()) > 1:
            return reject("Ambiguous deletion. Name a single topic.")
        return {"action": action.upper(), "key": key, "value": None}
    if action != "set" or _forget.search(text) or _expire.search(text) or _retract.search(text):
        return reject("Expected a supported operation.")
    if not value.strip() or value not in evidence or len(value) > 300 or len(value.splitlines()) != 1:
        return reject("Value must be a short exact quote within the evidence.")
    if not _explicit.search(text) or re.search(r"(?i)^(?:do I|did I|what|which|why|how|when|where|who)\b", text):
        return reject("No explicit durable user statement.")
    topic = _topic_key(key)
    if topic not in _aliases.values() and key.casefold() not in text.casefold():
        return reject("Topic was not named by the user.")
    if topic == "Programming language" and not (
        _languages.fullmatch(value) or re.search(r"(?i)programming language|编程语言", text)
    ):
        return reject("No explicit programming language in this quote.")
    if topic == "Response language" and not re.search(r"(?i)reply|respond|answer|speak|explain|回复|回答|解释", text):
        return reject("No explicit response language preference.")
    if topic == "Learning goal" and not re.search(r"(?i)learn|study|understand|master|学|掌握", text):
        return reject("No learning objective in the message.")
    if topic in ("Name", "Location", "Occupation") and not re.search({
        "Name": r"(?i)my name|call me|我叫|名字", "Location": r"(?i)live|based|city|location|住|城市",
        "Occupation": r"(?i)work|occupation|job|I am a|职业|工作",
    }[topic], text):
        return reject("No explicit statement for this topic.")
    if key not in notes and any(_normalize(v) == _normalize(value) for v in notes.values()):
        return {"action": "NO_CHANGE", "key": key, "reason": "Already saved under another topic."}
    if key in notes and _normalize(notes[key]) != _normalize(value) and (
        "\n" in notes[key] or topic in ("Preference", "Decision", "Reference")
    ):
        return reject("Ambiguous replacement. Use a more specific topic.")
    return {"action": "SUPERSEDE" if key in notes else "ADD", "key": key, "value": value.strip()}


class MemoryManager:
    """One FIFO worker per app so later corrections win, including across chats."""

    def __init__(self):
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="memory")

    def close(self):
        self.worker.shutdown(wait=True)

    def dream(self, path: Path, trace: Trace) -> str:
        """Run behind pending reviews. Never guess which conflicting legacy fact is current."""
        return self.worker.submit(self._consolidate, path, trace).result()

    @staticmethod
    def _consolidate(path: Path, trace: Trace) -> str:
        end = trace.start("MemoryManager.consolidate", {"command": "/dream", "model": None})
        try:
            store = MemoryStore(path, trace)
            seen = {}
            duplicates = []
            conflicts = []
            for key, value in store.list_topics().items():
                topic = _topic_key(key).casefold()
                variants = seen.setdefault(topic, {})
                normalized = value.casefold().strip()
                if normalized and normalized in variants:
                    store.expire(key, reason="Duplicate")
                    duplicates.append({"removed": key, "duplicateOf": variants[normalized]})
                else:
                    if variants:
                        conflicts.append([next(iter(variants.values())), key])
                    variants[normalized] = key
            end({"duplicates": duplicates, "conflictsKept": conflicts})
            return (f"Expired {len(duplicates)} duplicate topics. "
                    f"Kept {len(conflicts)} conflicting pairs for review.")
        except OSError as exc:
            end({"error": type(exc).__name__}, "failed")
            raise

    def schedule(self, path: Path, text: str, proposals: list[dict], extractor: MemoryExtractor | None,
                 trace: Trace):
        trace.send({"method": "MemoryManager.review", "status": "queued",
                    "model": extractor.model if extractor else "manual"})
        return self.worker.submit(self.review, path.absolute(), text, proposals.copy(), extractor, trace, now())

    @staticmethod
    def validate(fact: dict, text: str, notes: dict[str, str], handled: set[str], source: str,
                 trace: Trace, store: MemoryStore, at):
        done = trace.start("MemoryManager.validate", {
            "source": source, "candidate": fact, "message": text, "existingKeys": list(notes),
        })
        decision = _decide(fact, text, notes)
        key = decision.get("key")
        if key:
            decision["before"] = notes.get(key)
        if key and key in handled:
            decision = {"action": "NO_CHANGE", "key": key, "reason": "Already reviewed this topic."}
        if decision["action"] in ("ADD", "SUPERSEDE", "EXPIRE"):
            try:
                if decision["action"] == "EXPIRE":
                    expiry = re.search(r"(?i)\b(?:on|at|until)\s+(\d{4}-\d{2}-\d{2}(?:T[\d:+.Z-]+)?)", text)
                    when = instant(expiry[1]) if expiry else at
                    if not store.read(key, as_of=when):
                        raise ValueError("No active version at the requested time.")
                    decision.update(valid_until=stamp(when), reason="Retracted" if _retract.search(text) else "Expired")
                else:
                    start, end = interval(text, fact, at)
                    versions = store.versions(key)
                    previous = versions[-1] if versions else None
                    if previous and previous.valid_from > start:
                        raise ValueError("This would overwrite a later version. Review the timeline first.")
                    if previous and previous.active(start) and _normalize(previous.value) == _normalize(decision["value"]) and (
                        end is None or end == previous.valid_until
                    ):
                        decision = {"action": "NO_CHANGE", "key": key, "reason": "Already saved."}
                    else:
                        supersede = previous and previous.active(start)
                        decision.update(action="SUPERSEDE" if supersede else "ADD",
                                        valid_from=stamp(start), valid_until=stamp(end),
                                        reason="New value for this topic." if supersede else "New fact from the user.")
            except (ValueError, OverflowError) as error:
                decision = {"action": "REJECT", "reason": str(error)}
        elif decision["action"] == "DELETE":
            decision["reason"] = "Explicit request to forget all saved versions of this topic."
        done(decision)
        return decision

    @staticmethod
    def review(path: Path, text: str, proposals: list[dict], extractor: MemoryExtractor | None,
               trace: Trace, at=None) -> list[dict]:
        at = at or now()
        skip = SECRET.search(text) or _skip.search(text)
        end = trace.start("MemoryManager.review", {
            "message": "[withheld]" if skip else text, "proposals": [] if skip else proposals,
            "model": extractor.model if extractor else "manual",
        })
        decisions = []
        failed = False
        try:
            if skip:
                end({"reason": "Sensitive, temporary, hypothetical or opted out. No extraction."}, "skipped")
                return []
            store = MemoryStore(path, trace)
            notes = store.list_topics()
            if _forget.search(text):
                # A user can erase a topic even after its last version expired.
                for item in store.timeline():
                    notes.setdefault(item["key"], item["value"])
            candidates = []
            if extractor:
                try:
                    keys = [k for k in notes if not SECRET.search(k)]
                    candidates = extractor.extract(text, keys[-200:], trace)
                except Exception:
                    failed = True
            sources = [("rules", _rules(text, notes) if extractor else []),
                       ("extractor", candidates), ("memory_write", proposals)]
            handled = set()
            for source, facts in sources:
                for fact in facts:
                    decision = MemoryManager.validate(fact, text, notes, handled, source, trace, store, at)
                    key = decision.get("key")
                    decisions.append(decision)
                    if key:
                        handled.add(key)
                    if decision["action"] == "DELETE":
                        store.delete(key)
                        notes.pop(key)
                    elif decision["action"] == "EXPIRE":
                        store.expire(key, decision["valid_until"], decision["reason"])
                    elif decision["action"] in ("ADD", "SUPERSEDE"):
                        evidence = statement(text, fact) if decision["valid_until"] else fact["evidence"]
                        store.write(key, decision["value"], valid_from=decision["valid_from"],
                                    valid_until=decision["valid_until"], source=evidence,
                                    description=fact.get("description", ""))
                        notes[key] = decision["value"]
            end({"decisions": decisions, "reason": "No proposed facts." if not decisions else "",
                 "extractorFailed": failed}, "failed" if failed else "done")
            return decisions
        except Exception as exc:
            end({"error": type(exc).__name__, "decisions": decisions}, "failed")
            raise
