import httpx
import pytest

from agentpipe.llm import LLMFatalError, LLMOutputError, check_required, make_llm, parse_json
from agentpipe.llm.ollama import OllamaLLM
from agentpipe.llm.openai_compat import OpenAICompatibleLLM


@pytest.mark.parametrize(
    ("text", "expected"),
    [('{"a": 1}', {"a": 1}), ('Sure! {"a": 1} hope that helps', {"a": 1}), ('```json\n{"a": [1]}\n```', {"a": [1]})],
)
def test_parse_json(text, expected):
    assert parse_json(text) == expected


@pytest.mark.parametrize("text", ["no json here", '{"a": ', "[1, 2]"])
def test_parse_json_rejects(text):
    with pytest.raises(LLMOutputError):
        parse_json(text)


def test_check_required():
    schema = {"required": ["a", "b"]}
    assert check_required({"a": 1, "b": 2}, schema)
    with pytest.raises(LLMOutputError, match="b"):
        check_required({"a": 1}, schema)


def test_make_llm():
    assert make_llm("ollama:qwen2.5:3b").name == "ollama:qwen2.5:3b"
    assert make_llm("openai:llama-3.1-8b").name == "openai:llama-3.1-8b"
    with pytest.raises(ValueError):
        make_llm("mystery:model")


def fake_post(status: int, payload: dict, seen: dict):
    def post(url, json=None, headers=None, timeout=None):
        seen.update(url=url, body=json, headers=headers)
        return httpx.Response(status, json=payload, request=httpx.Request("POST", url))

    return post


def test_ollama_sends_schema_and_reads_tokens(monkeypatch):
    seen: dict = {}
    payload = {"message": {"content": '{"ok": true}'}, "prompt_eval_count": 12, "eval_count": 3}
    monkeypatch.setattr(httpx, "post", fake_post(200, payload, seen))
    completion = OllamaLLM("qwen2.5:7b", host="http://runner:11434").complete(
        "hi", system="sys", schema={"type": "object"}
    )
    assert seen["url"] == "http://runner:11434/api/chat"
    assert seen["body"]["format"] == {"type": "object"}
    assert seen["body"]["messages"][0] == {"role": "system", "content": "sys"}
    assert (completion.text, completion.input_tokens, completion.output_tokens) == ('{"ok": true}', 12, 3)


def test_ollama_missing_model_is_fatal(monkeypatch):
    monkeypatch.setattr(httpx, "post", fake_post(404, {"error": "model not found"}, {}))
    with pytest.raises(LLMFatalError):
        OllamaLLM("nope").complete("hi")


def test_openai_compatible_uses_json_schema_response_format(monkeypatch):
    seen: dict = {}
    payload = {"choices": [{"message": {"content": "{}"}}], "usage": {"prompt_tokens": 5, "completion_tokens": 1}}
    monkeypatch.setattr(httpx, "post", fake_post(200, payload, seen))
    llm = OpenAICompatibleLLM("m", base_url="http://localhost:1234/v1", api_key="test-key")
    completion = llm.complete("hi", schema={"type": "object"})
    assert seen["url"] == "http://localhost:1234/v1/chat/completions"
    assert seen["body"]["response_format"]["json_schema"]["schema"] == {"type": "object"}
    assert seen["headers"]["Authorization"] == "Bearer test-key"
    assert completion.input_tokens == 5
