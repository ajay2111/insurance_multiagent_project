"""AWS Bedrock Converse provider (lazy boto3 import)."""

from .base import BaseLLMProvider, LLMError, LLMResponse


class BedrockProvider(BaseLLMProvider):
    provider_name = "bedrock"

    def __init__(self, *, model, region=None, timeout=30):
        if not (model or "").strip():
            raise LLMError("Bedrock model is not configured.")
        self._model_name = model
        self.region = region
        self.timeout = timeout
        self._client = None

    @property
    def model_name(self):
        return self._model_name

    def _get_client(self):
        if self._client is not None:
            return self._client
        try:
            import boto3
        except ImportError as exc:
            raise LLMError("boto3 is required for the Bedrock provider.") from exc
        try:
            self._client = boto3.client(
                "bedrock-runtime",
                region_name=self.region,
                config=None,
            )
        except Exception as exc:
            raise LLMError("Bedrock client could not be initialised.") from exc
        return self._client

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
        client = self._get_client()
        system_blocks = [{"text": str(system)}] if system else []
        if json_mode:
            system_blocks.append(
                {"text": "Return a single valid JSON object and nothing else."}
            )
        try:
            response = client.converse(
                modelId=self.model_name,
                messages=[
                    {"role": "user", "content": [{"text": str(prompt)}]}
                ],
                system=system_blocks,
                inferenceConfig={
                    "maxTokens": int(max_tokens or 512),
                    "temperature": (
                        float(temperature) if temperature is not None else 0.0
                    ),
                },
            )
            text = (
                response.get("output", {})
                .get("message", {})
                .get("content", [{}])[0]
                .get("text", "")
            )
            usage = response.get("usage") or {}
            return LLMResponse(
                text=str(text),
                model_name=self.model_name,
                provider=self.provider_name,
                prompt_tokens=int(usage.get("inputTokens") or 0),
                completion_tokens=int(usage.get("outputTokens") or 0),
                metadata={"stop_reason": response.get("stopReason")},
            )
        except Exception as exc:
            raise LLMError("Bedrock invocation failed.") from exc
