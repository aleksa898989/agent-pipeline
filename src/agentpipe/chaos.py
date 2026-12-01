import random
import threading
from collections.abc import Callable

from agentpipe.corpus import Document
from agentpipe.llm import LLM, Completion, LLMError
from agentpipe.trace import Tracer


class ToolError(Exception):
    retryable = True


class ToolTimeout(ToolError):
    pass


class Chaos:
    """Injects faults: each tool or LLM call fails with probability `rate`."""

    def __init__(self, rate: float = 0.0, seed: int = 0):
        self.rate = rate
        self._rng = random.Random(seed)
        self._lock = threading.Lock()

    def roll(self) -> float | None:
        with self._lock:
            if self.rate <= 0 or self._rng.random() >= self.rate:
                return None
            return self._rng.random()


class ChaosLLM:
    def __init__(self, llm: LLM, chaos: Chaos, tracer: Tracer):
        self.llm = llm
        self.chaos = chaos
        self.tracer = tracer
        self.name = llm.name

    def complete(self, prompt: str, *, system: str = "", schema: dict | None = None) -> Completion:
        fault = self.chaos.roll()
        if fault is not None and (schema is None or fault < 0.5):
            self.tracer.event("chaos", "fault", target="llm", fault="llm_error")
            raise LLMError("injected: model server unavailable")
        if fault is not None:
            self.tracer.event("chaos", "fault", target="llm", fault="malformed_output")
            return Completion(text='Sure! Here is the JSON you asked for: {"answer": "')
        return self.llm.complete(prompt, system=system, schema=schema)


class ChaosSearch:
    def __init__(self, search: Callable[[str, int], list[Document]], chaos: Chaos, tracer: Tracer):
        self.search = search
        self.chaos = chaos
        self.tracer = tracer

    def __call__(self, query: str, k: int = 5) -> list[Document]:
        fault = self.chaos.roll()
        if fault is not None and fault < 0.5:
            self.tracer.event("chaos", "fault", target="tool", fault="tool_error")
            raise ToolError("injected: search backend returned 503")
        if fault is not None:
            self.tracer.event("chaos", "fault", target="tool", fault="tool_timeout")
            raise ToolTimeout("injected: search timed out")
        return self.search(query, k)
