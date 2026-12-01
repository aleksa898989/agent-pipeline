from agentpipe.llm.base import (
    LLM,
    Completion,
    LLMError,
    LLMFatalError,
    LLMOutputError,
    LLMRefusal,
    check_required,
    parse_json,
)

__all__ = [
    "LLM",
    "Completion",
    "LLMError",
    "LLMFatalError",
    "LLMOutputError",
    "LLMRefusal",
    "check_required",
    "make_llm",
    "parse_json",
]


def make_llm(spec: str) -> LLM:
    """Build a model from "provider:model", e.g. ollama:qwen2.5:7b, anthropic:claude-opus-5-5, openai:my-model."""
    provider, _, model = spec.partition(":")
    if provider == "ollama":
        from agentpipe.llm.ollama import OllamaLLM

        return OllamaLLM(model or "qwen2.5:7b")
    if provider == "anthropic":
        from agentpipe.llm.anthropic_llm import AnthropicLLM

        return AnthropicLLM(model or "claude-opus-5-5")
    if provider == "openai":
        from agentpipe.llm.openai_compat import OpenAICompatibleLLM

        if not model:
            raise ValueError("openai provider needs a model name, e.g. openai:llama-3.1-8b")
        return OpenAICompatibleLLM(model)
    raise ValueError(f"Unknown provider {provider!r}; use ollama, anthropic or openai")
