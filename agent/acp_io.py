"""Run a synchronous agent loop with cancellable model requests over ACP."""

import asyncio
from concurrent.futures import CancelledError
from contextlib import contextmanager
from queue import Queue
from urllib.request import Request, proxy_bypass

import httpx

from agent.config import GEMMA_BASE_URL


class TurnIO:
    """The agent runs on a worker thread. ACP and HTTP share the asyncio loop."""

    def __init__(self):
        self.loop = asyncio.get_running_loop()
        self.pending = set()
        self.cancelled = False

    async def _run(self, operation):
        if self.cancelled:
            operation.close()
            raise asyncio.CancelledError
        task = asyncio.current_task()
        self.pending.add(task)
        try:
            return await operation
        finally:
            self.pending.discard(task)

    def submit(self, operation):
        return asyncio.run_coroutine_threadsafe(self._run(operation), self.loop)

    def cancel(self):
        self.cancelled = True
        for task in self.pending:
            task.cancel()

    def count_reasoning(self, text: str) -> int | None:
        """Re-tokenize only on Gemma's loopback server. Discard the text after counting."""
        async def count():
            async with httpx.AsyncClient(timeout=2, trust_env=False) as client:
                response = await client.post(
                    GEMMA_BASE_URL.removesuffix("/v1") + "/tokenize",
                    json={"content": text, "add_special": False, "parse_special": False},
                )
                response.raise_for_status()
                return len(response.json()["tokens"])

        try:
            return self.submit(count()).result()
        except (httpx.HTTPError, KeyError, ValueError, TypeError):
            return None  # An optional metric should never cost the user a reply.

    @contextmanager
    def stream(self, request: Request, timeout: float):
        """Feed the selected provider's stream parser, including while awaiting Stop."""
        lines = Queue()

        async def read():
            # Respect Windows proxy exclusions, especially for local model servers.
            local = request.host.startswith("127.0.0.1:")
            async with httpx.AsyncClient(timeout=timeout, trust_env=not (local or proxy_bypass(request.host))) as client:
                async with client.stream(
                    "POST", request.full_url, headers=request.headers, content=request.data
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        lines.put(line.encode())

        reader = self.submit(read())
        reader.add_done_callback(lambda _: lines.put(None))
        try:
            yield iter(lines.get, None)
            reader.result()  # Propagate HTTP errors and cancellation to the agent loop.
        finally:
            reader.cancel()

    def check(self):
        if self.cancelled:
            raise CancelledError
