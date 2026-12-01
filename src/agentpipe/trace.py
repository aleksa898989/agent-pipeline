import threading
import time

from agentpipe.llm import LLM, Completion


class Tracer:
    """Thread-safe event log for one pipeline run. Parallel workers write to it concurrently."""

    def __init__(self):
        self.events: list[dict] = []
        self._lock = threading.Lock()
        self._start = time.perf_counter()

    def event(self, node: str, kind: str, **detail) -> None:
        with self._lock:
            self.events.append({"t": round(time.perf_counter() - self._start, 3), "node": node, "kind": kind, **detail})

    def count(self, kind: str) -> int:
        return sum(1 for e in self.events if e["kind"] == kind)

    def total(self, key: str) -> int:
        return sum(e.get(key, 0) for e in self.events)


class MeteredLLM:
    def __init__(self, llm: LLM, tracer: Tracer):
        self.llm = llm
        self.tracer = tracer
        self.name = llm.name

    def complete(self, prompt: str, *, system: str = "", schema: dict | None = None) -> Completion:
        completion = self.llm.complete(prompt, system=system, schema=schema)
        self.tracer.event(
            "llm",
            "llm_call",
            input_tokens=completion.input_tokens,
            output_tokens=completion.output_tokens,
            seconds=round(completion.seconds, 3),
        )
        return completion
