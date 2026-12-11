"""Configurable LLM provider abstraction."""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


class LLMError(Exception):
    """Controlled LLM provider failure."""


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model_name: str
    provider: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    metadata: dict = field(default_factory=dict)

    @property
    def total_tokens(self):
        return self.prompt_tokens + self.completion_tokens

    def usage(self):
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


class BaseLLMProvider(ABC):
    provider_name = "base"

    @property
    @abstractmethod
    def model_name(self) -> str:
        ...

    @abstractmethod
    def invoke(
        self,
        prompt,
        *,
        system=None,
        fallback="",
        max_tokens=None,
        temperature=None,
        json_mode=False,
    ) -> LLMResponse:
        """Generate text; raise ``LLMError`` on a provider failure."""

    @staticmethod
    def estimate_tokens(text):
        text = str(text or "")
        return math.ceil(len(text) / 4) if text else 0

    def _fallback(self, fallback, *, metadata=None):
        text = str(fallback or "")
        return LLMResponse(
            text=text,
            model_name=self.model_name,
            provider=self.provider_name,
            prompt_tokens=0,
            completion_tokens=self.estimate_tokens(text),
            metadata=dict(metadata or {"fallback": True}),
        )
