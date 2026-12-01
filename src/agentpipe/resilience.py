import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

from agentpipe.chaos import ToolError
from agentpipe.llm import LLM, LLMError, LLMOutputError, check_required, parse_json
from agentpipe.trace import Tracer

T = TypeVar("T")

REPAIR = """

Your previous answer could not be used: {error}.
Reply again with only a JSON object that matches the requested format. No prose, no code fences."""


@dataclass(frozen=True)
class Policy:
    """`enabled=False` is the naive baseline: one attempt, no repair, no fallbacks, errors crash the run."""

    enabled: bool = True
    max_attempts: int = 3
    backoff_seconds: float = 0.25

    @property
    def attempts(self) -> int:
        return self.max_attempts if self.enabled else 1

    def wait(self, attempt: int) -> None:
        if self.backoff_seconds:
            time.sleep(self.backoff_seconds * 2 ** (attempt - 1))


NAIVE = Policy(enabled=False)
RESILIENT = Policy(enabled=True)


def with_retries(fn: Callable[[], T], policy: Policy, tracer: Tracer, label: str) -> T:
    for attempt in range(1, policy.attempts + 1):
        try:
            result = fn()
        except (ToolError, LLMError) as e:
            if not e.retryable or attempt == policy.attempts:
                tracer.event(label, "gave_up", attempt=attempt, error=f"{type(e).__name__}: {e}")
                raise
            tracer.event(label, "retry", attempt=attempt, error=type(e).__name__)
            policy.wait(attempt)
            continue
        if attempt > 1:
            tracer.event(label, "recovered", attempt=attempt)
        return result
    raise AssertionError("unreachable")


def complete_json(
    llm: LLM,
    prompt: str,
    schema: dict,
    policy: Policy,
    tracer: Tracer,
    label: str,
    system: str = "",
) -> dict:
    """Ask for JSON. A malformed answer gets a repair prompt quoting the error; transient errors get backoff."""
    current = prompt
    for attempt in range(1, policy.attempts + 1):
        try:
            data = check_required(parse_json(llm.complete(current, system=system, schema=schema).text), schema)
        except LLMError as e:
            if not e.retryable or attempt == policy.attempts:
                tracer.event(label, "gave_up", attempt=attempt, error=f"{type(e).__name__}: {e}")
                raise
            tracer.event(label, "retry", attempt=attempt, error=type(e).__name__)
            if isinstance(e, LLMOutputError):
                current = prompt + REPAIR.format(error=e)
            else:
                policy.wait(attempt)
            continue
        if attempt > 1:
            tracer.event(label, "recovered", attempt=attempt)
        return data
    raise AssertionError("unreachable")
