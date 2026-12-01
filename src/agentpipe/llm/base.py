import json
from dataclasses import dataclass
from typing import Protocol


@dataclass
class Completion:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0


class LLMError(Exception):
    """A failed model call. Retryable unless a subclass says otherwise."""

    retryable = True


class LLMOutputError(LLMError):
    """The model answered, but not in the requested format."""


class LLMFatalError(LLMError):
    retryable = False


class LLMRefusal(LLMFatalError):
    pass


class LLM(Protocol):
    name: str

    def complete(self, prompt: str, *, system: str = "", schema: dict | None = None) -> Completion: ...


def parse_json(text: str) -> dict:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise LLMOutputError("no JSON object in output") from None
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError as e:
            raise LLMOutputError(f"invalid JSON: {e.msg}") from None
    if not isinstance(data, dict):
        raise LLMOutputError("JSON output is not an object")
    return data


def check_required(data: dict, schema: dict) -> dict:
    missing = [key for key in schema.get("required", []) if key not in data]
    if missing:
        raise LLMOutputError(f"missing keys: {', '.join(missing)}")
    return data
