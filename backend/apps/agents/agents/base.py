"""Base class and result types for the agent layer."""

import json
import logging
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from apps.agents.llm import LLMError, get_llm_provider
from apps.agents.prompts import get_prompt, missing_for, render_prompt
from apps.agents.schemas import AgentOutputError, validate_agent_output

logger = logging.getLogger("apps.agents")

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


class AgentExecutionError(Exception):
    """Controlled agent failure. The graph layer decides whether to retry."""

    code = "agent_failed"

    def __init__(self, message, *, code=None):
        super().__init__(message)
        if code:
            self.code = code


@dataclass
class AgentResult:
    name: str
    output: dict
    model_name: str = ""
    provider: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    warnings: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def usage(self):
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
        }


class BaseAgent(ABC):
    """
    One deterministic analysis step.

    ``analyze`` contains business logic only and must not write to the
    database. The optional LLM only rewrites an already-computed result into
    narrative prose; it can never change amounts, scores or recommendations.
    """

    name = "base"
    output_key = ""
    prompt_name = ""
    critical = False

    def __init__(self, *, llm=None):
        self.llm = llm

    @abstractmethod
    def analyze(self, context):
        """Return a schema-valid output dictionary."""

    def run(self, context):
        started = time.perf_counter()
        warnings = []
        metadata = {}
        try:
            output = self.analyze(context)
        except AgentExecutionError:
            raise
        except Exception as exc:
            logger.exception("agent_analysis_failed agent=%s", self.name)
            raise AgentExecutionError("Agent analysis failed.") from exc

        output = validate_agent_output(self.output_key, output)
        narrative = self._maybe_narrate(context, output, warnings, metadata)
        if narrative:
            output = dict(output)
            output["narrative"] = narrative

        return AgentResult(
            name=self.name,
            output=output,
            model_name=metadata.get("model_name", ""),
            provider=metadata.get("provider", ""),
            prompt_tokens=metadata.get("prompt_tokens", 0),
            completion_tokens=metadata.get("completion_tokens", 0),
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            warnings=warnings,
            metadata={
                key: value
                for key, value in metadata.items()
                if key
                not in {
                    "model_name",
                    "provider",
                    "prompt_tokens",
                    "completion_tokens",
                }
            },
        )

    def _maybe_narrate(self, context, output, warnings, metadata):
        if not self.prompt_name:
            return ""
        provider = self.llm or get_llm_provider()
        if getattr(provider, "provider_name", "") == "deterministic":
            return ""

        try:
            spec = get_prompt(self.prompt_name)
            prompt = render_prompt(self.prompt_name, **missing_for(self.prompt_name, output))
            response = provider.invoke(
                prompt,
                system=(
                    "You rewrite deterministic insurance analysis. Never invent "
                    "facts or change numbers. Return JSON only."
                ),
                fallback="",
                max_tokens=spec.max_chars // 3,
                json_mode=True,
            )
        except LLMError:
            warnings.append("LLM narrative generation failed; deterministic text kept.")
            logger.warning("agent_llm_failed agent=%s", self.name)
            return ""
        except Exception:
            warnings.append("LLM narrative generation failed; deterministic text kept.")
            logger.exception("agent_llm_unexpected agent=%s", self.name)
            return ""

        metadata.update(
            {
                "model_name": response.model_name,
                "provider": response.provider,
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
            }
        )
        narrative = self._extract_narrative(response.text, spec)
        if not narrative:
            warnings.append("LLM narrative was not usable; deterministic text kept.")
        return narrative

    @staticmethod
    def _extract_narrative(text, spec):
        raw = (text or "").strip()
        if not raw:
            return ""
        try:
            payload = json.loads(raw)
        except (TypeError, ValueError):
            return ""
        if not isinstance(payload, dict):
            return ""
        value = payload.get(spec.response_field, "")
        if not isinstance(value, str):
            return ""
        value = _CONTROL_CHARS.sub(" ", value)
        value = " ".join(value.split())
        if not value:
            return ""
        return value[: spec.max_chars]


__all__ = [
    "AgentExecutionError",
    "AgentOutputError",
    "AgentResult",
    "BaseAgent",
]
