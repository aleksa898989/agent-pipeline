import os
import time

import httpx

from agentpipe.llm.base import Completion, LLMError, LLMFatalError


class OllamaLLM:
    def __init__(
        self,
        model: str = "qwen2.5:7b",
        host: str | None = None,
        num_ctx: int = 8192,
        num_thread: int = 4,
        timeout: float = 300.0,
    ):
        self.model = model
        self.name = f"ollama:{model}"
        self.host = (host or os.environ.get("OLLAMA_HOST_URL", "http://localhost:11434")).rstrip("/")
        self.options = {"temperature": 0, "num_ctx": num_ctx, "num_thread": num_thread}
        self.timeout = timeout

    def complete(self, prompt: str, *, system: str = "", schema: dict | None = None) -> Completion:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        body = {"model": self.model, "messages": messages, "stream": False, "options": self.options}
        if schema:
            body["format"] = schema
        start = time.perf_counter()
        try:
            response = httpx.post(f"{self.host}/api/chat", json=body, timeout=self.timeout)
        except httpx.HTTPError as e:
            raise LLMError(f"ollama request failed: {e}") from e
        if response.status_code == 404:
            raise LLMFatalError(f"ollama model not found: {self.model} (run `ollama pull {self.model}`)")
        if response.status_code >= 400:
            raise LLMError(f"ollama returned {response.status_code}: {response.text[:200]}")
        data = response.json()
        return Completion(
            text=data["message"]["content"],
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
            seconds=time.perf_counter() - start,
        )
