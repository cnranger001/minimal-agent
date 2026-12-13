"""In-memory, per-exchange trace. Never send headers, model reasoning or exceptions."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from time import perf_counter
from uuid import uuid4


SECRET = re.compile(
    r"(?i)(?:\b|_)(?:api[ _-]?key|password|passphrase|access[ _-]?token|private[ _-]?key|"
    r"secret|bearer|credit card|ssn)\b|\b(?:sk-|AIza|ghp_)[\w-]{8,}|密码|密钥|身份证"
)


def safe(value):
    if isinstance(value, str):
        if SECRET.search(value):
            return "[sensitive content hidden]"
        return value if len(value) <= 8000 else value[:8000] + "… [truncated]"
    if isinstance(value, dict):
        return {safe(k): "[hidden]" if SECRET.search(k) else safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(x) for x in value]
    return value


@dataclass
class Trace:
    emit: Callable[[dict], None] | None = None

    def start(self, method: str, inputs: dict):
        call = {"id": uuid4().hex, "method": method,
                "time": datetime.now().astimezone().isoformat(timespec="milliseconds"),
                "input": safe(inputs)}
        self.send({**call, "status": "running"})
        started = perf_counter()

        def finish(output, status="done"):
            self.send({**call, "status": status, "output": safe(output),
                       "ms": round((perf_counter() - started) * 1000, 1)})

        return finish

    def send(self, event):
        if self.emit:
            self.emit(event)
