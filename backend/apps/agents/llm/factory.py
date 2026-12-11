"""Cached LLM provider factory."""

import threading

from django.conf import settings

from .base import BaseLLMProvider, LLMError
from .bedrock import BedrockProvider
from .deterministic import DeterministicLLMProvider
from .openai_compatible import OpenAICompatibleProvider

_PROVIDERS = ("deterministic", "openai_compatible", "bedrock")
_provider = None
_provider_key = None
_lock = threading.Lock()


def build_provider(provider=None, model=None):
    provider = provider or getattr(
        settings, "AGENT_LLM_PROVIDER", "deterministic"
    )
    model = model or getattr(settings, "AGENT_LLM_MODEL", "deterministic-local")
    if provider not in _PROVIDERS:
        raise LLMError("Unknown LLM provider.")

    if provider == "openai_compatible":
        return OpenAICompatibleProvider(
            base_url=getattr(settings, "AGENT_LLM_BASE_URL", ""),
            model=model,
            api_key=getattr(settings, "AGENT_LLM_API_KEY", ""),
            timeout=getattr(settings, "AGENT_LLM_TIMEOUT", 30),
            max_retries=getattr(settings, "AGENT_LLM_MAX_RETRIES", 1),
            retry_backoff=getattr(settings, "AGENT_LLM_RETRY_BACKOFF", 1),
        )
    if provider == "bedrock":
        return BedrockProvider(
            model=model,
            region=getattr(settings, "AGENT_LLM_REGION", None),
            timeout=getattr(settings, "AGENT_LLM_TIMEOUT", 30),
        )
    return DeterministicLLMProvider(model)


def get_llm_provider(provider=None, model=None):
    global _provider, _provider_key

    provider = provider or getattr(
        settings, "AGENT_LLM_PROVIDER", "deterministic"
    )
    model = model or getattr(settings, "AGENT_LLM_MODEL", "")
    key = (provider, model)
    with _lock:
        if _provider is not None and _provider_key == key:
            return _provider
        _provider = build_provider(provider, model)
        _provider_key = key
        return _provider


def reset_llm_provider():
    global _provider, _provider_key
    with _lock:
        _provider = None
        _provider_key = None


__all__ = [
    "BaseLLMProvider",
    "get_llm_provider",
    "build_provider",
    "reset_llm_provider",
]
