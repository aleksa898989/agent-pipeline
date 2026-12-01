import os
import time

import httpx

from agentpipe.llm.base import Completion, LLMError, LLMFatalError


class OpenAICompatibleLLM:
    """Any server speaking the OpenAI chat-completions protocol: vLLM, LM Studio, llama.cpp, OpenRouter."""

    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None, timeout: float = 300.0):
        self.model = model
        self.name = f"openai:{model}"
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.timeout = timeout

    def complete(self, prompt: str, *, system: str = "", schema: dict | None = None) -> Completion:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        body: dict = {"model": self.model, "messages": messages, "temperature": 0}
        if schema:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": schema, "strict": True},
            }
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        start = time.perf_counter()
        try:
            response = httpx.post(f"{self.base_url}/chat/completions", json=body, headers=headers, timeout=self.timeout)
        except httpx.HTTPError as e:
            raise LLMError(f"request failed: {e}") from e
        if response.status_code in (400, 401, 403, 404):
            raise LLMFatalError(f"server returned {response.status_code}: {response.text[:200]}")
        if response.status_code >= 400:
            raise LLMError(f"server returned {response.status_code}: {response.text[:200]}")
        data = response.json()
        usage = data.get("usage") or {}
        return Completion(
            text=data["choices"][0]["message"].get("content") or "",
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            seconds=time.perf_counter() - start,
        )
