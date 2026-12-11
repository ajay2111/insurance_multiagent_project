"""OpenAI-compatible chat provider (vLLM, Ollama, Qwen gateways)."""

import time

from django.conf import settings

from .base import BaseLLMProvider, LLMError, LLMResponse


class OpenAICompatibleProvider(BaseLLMProvider):
    provider_name = "openai_compatible"

    def __init__(
        self,
        *,
        base_url,
        model,
        api_key="",
        timeout=30,
        max_retries=1,
        retry_backoff=1,
    ):
        if not (base_url or "").strip():
            raise LLMError("LLM base URL is not configured.")
        if not (model or "").strip():
            raise LLMError("LLM model is not configured.")
        self.base_url = base_url.rstrip("/")
        self._model_name = model
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max(int(max_retries), 0)
        self.retry_backoff = max(float(retry_backoff), 0.0)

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
        try:
            import requests
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise LLMError("requests is not installed.") from exc

        messages = []
        if system:
            messages.append({"role": "system", "content": str(system)})
        messages.append({"role": "user", "content": str(prompt)})
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": (
                float(temperature)
                if temperature is not None
                else float(getattr(settings, "AGENT_LLM_TEMPERATURE", 0.0))
            ),
            "max_tokens": int(
                max_tokens or getattr(settings, "AGENT_LLM_MAX_TOKENS", 512)
            ),
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                response = requests.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers=headers,
                    timeout=self.timeout,
                )
                response.raise_for_status()
                data = response.json()
                choices = data.get("choices") or []
                if not choices:
                    raise LLMError("LLM returned no choices.")
                text = (choices[0].get("message") or {}).get("content") or ""
                usage = data.get("usage") or {}
                return LLMResponse(
                    text=str(text),
                    model_name=str(data.get("model") or self.model_name),
                    provider=self.provider_name,
                    prompt_tokens=int(usage.get("prompt_tokens") or 0),
                    completion_tokens=int(usage.get("completion_tokens") or 0),
                    metadata={"finish_reason": choices[0].get("finish_reason")},
                )
            except LLMError:
                raise
            except Exception as exc:
                last_error = exc
                if attempt < self.max_retries:
                    if self.retry_backoff:
                        time.sleep(self.retry_backoff * (attempt + 1))
                    continue
        raise LLMError("LLM request failed.") from last_error
