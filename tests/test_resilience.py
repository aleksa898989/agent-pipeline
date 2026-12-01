import pytest

from agentpipe.chaos import Chaos, ChaosLLM, ChaosSearch, ToolError, ToolTimeout
from agentpipe.llm import Completion, LLMError, LLMFatalError, LLMOutputError
from agentpipe.resilience import NAIVE, Policy, complete_json, with_retries
from agentpipe.trace import Tracer

FAST = Policy(enabled=True, backoff_seconds=0)
SCHEMA = {"type": "object", "required": ["x"]}


def flaky(failures: list[Exception], value="ok"):
    def fn():
        if failures:
            raise failures.pop(0)
        return value

    return fn


def test_with_retries_recovers():
    tracer = Tracer()
    assert with_retries(flaky([ToolTimeout("slow"), ToolError("503")]), FAST, tracer, "t") == "ok"
    assert tracer.count("retry") == 2 and tracer.count("recovered") == 1


def test_with_retries_gives_up_after_max_attempts():
    tracer = Tracer()
    with pytest.raises(ToolError):
        with_retries(flaky([ToolError("a"), ToolError("b"), ToolError("c")]), FAST, tracer, "t")
    assert tracer.count("gave_up") == 1


def test_naive_policy_never_retries():
    with pytest.raises(ToolError):
        with_retries(flaky([ToolError("a")]), NAIVE, Tracer(), "t")


def test_fatal_errors_are_not_retried():
    calls = []

    def fn():
        calls.append(1)
        raise LLMFatalError("bad request")

    with pytest.raises(LLMFatalError):
        with_retries(fn, FAST, Tracer(), "t")
    assert len(calls) == 1


class Script:
    name = "script"

    def __init__(self, outputs):
        self.outputs = outputs
        self.prompts = []

    def complete(self, prompt, *, system="", schema=None):
        self.prompts.append(prompt)
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return Completion(out)


def test_complete_json_repairs_malformed_output():
    llm = Script(["oops", '{"x": 1}'])
    assert complete_json(llm, "give x", SCHEMA, FAST, Tracer(), "t") == {"x": 1}
    assert "could not be used" in llm.prompts[1] and "no JSON object" in llm.prompts[1]


def test_complete_json_repairs_missing_keys_and_retries_transient_errors():
    llm = Script([LLMError("down"), '{"y": 1}', '{"x": 2}'])
    assert complete_json(llm, "give x", SCHEMA, FAST, Tracer(), "t") == {"x": 2}
    assert "missing keys: x" in llm.prompts[2]


def test_complete_json_naive_fails_fast():
    with pytest.raises(LLMOutputError):
        complete_json(Script(["oops", '{"x": 1}']), "give x", SCHEMA, NAIVE, Tracer(), "t")


def test_chaos_rates():
    tracer = Tracer()
    inner = Script(['{"x": 1}'] * 50)
    never = ChaosLLM(inner, Chaos(0.0), tracer)
    assert all(never.complete("p", schema=SCHEMA).text == '{"x": 1}' for _ in range(10))
    always = ChaosLLM(inner, Chaos(1.0, seed=1), tracer)
    outcomes = set()
    for _ in range(30):
        try:
            outcomes.add("malformed" if "Sure!" in always.complete("p", schema=SCHEMA).text else "ok")
        except LLMError:
            outcomes.add("error")
    assert outcomes == {"malformed", "error"}
    assert tracer.count("fault") == 30


def test_chaos_search_injects_both_fault_kinds():
    search = ChaosSearch(lambda q, k: [], Chaos(1.0, seed=3), Tracer())
    kinds = set()
    for _ in range(30):
        try:
            search("q")
        except ToolTimeout:
            kinds.add("timeout")
        except ToolError:
            kinds.add("error")
    assert kinds == {"timeout", "error"}
