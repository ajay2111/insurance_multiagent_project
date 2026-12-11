"""Dependency-free deterministic provider used for tests and local runs."""

from .base import BaseLLMProvider, LLMResponse


class DeterministicLLMProvider(BaseLLMProvider):
    provider_name = "deterministic"

    def __init__(self, model_name="deterministic-local"):
        self._model_name = model_name

    @property
    def model_name(self):
        return self._model_name

    def invoke(
        self,
        prompt,
        *,
        system=None,
        fallback="",
        max_tokens=None,
        temperature=None,
        json_mode=False,
    ):
        # The deterministic provider never invents text. Callers pass the
        # deterministic business-logic summary as the fallback.
        return LLMResponse(
            text=str(fallback or ""),
            model_name=self.model_name,
            provider=self.provider_name,
            prompt_tokens=self.estimate_tokens(f"{system or ''}\n{prompt}"),
            completion_tokens=self.estimate_tokens(fallback),
            metadata={"deterministic": True},
        )
