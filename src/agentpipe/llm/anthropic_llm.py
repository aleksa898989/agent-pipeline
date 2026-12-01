import time

from agentpipe.llm.base import Completion, LLMError, LLMFatalError, LLMRefusal

SERVER_FALLBACK_MODELS = {
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
}


class AnthropicLLM:
    """Claude through the official SDK. Credentials come from ANTHROPIC_API_KEY or an `ant auth login` profile."""

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium", max_tokens: int = 16000):
        import anthropic

        self._anthropic = anthropic
        self.client = anthropic.Anthropic()
        self.model = model
        self.name = f"anthropic:{model}"
        self.effort = effort
        self.max_tokens = max_tokens

    def complete(self, prompt: str, *, system: str = "", schema: dict | None = None) -> Completion:
        anthropic = self._anthropic
        output_config: dict = {"effort": self.effort}
        if schema:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        kwargs: dict = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
            "output_config": output_config,
        }
        if system:
            kwargs["system"] = system

        start = time.perf_counter()
        try:
            if self.model in SERVER_FALLBACK_MODELS:
                response = self.client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
                )
            else:
                response = self.client.messages.create(**kwargs)
        except anthropic.RateLimitError as e:
            raise LLMError(f"rate limited: {e.message}") from e
        except anthropic.InternalServerError as e:
            raise LLMError(f"server error: {e.message}") from e
        except anthropic.APIStatusError as e:
            raise LLMFatalError(f"API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise LLMError(f"connection error: {e}") from e

        if response.stop_reason == "refusal":
            raise LLMRefusal("model declined the request")
        text = "".join(block.text for block in response.content if block.type == "text")
        return Completion(
            text=text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            seconds=time.perf_counter() - start,
        )
