"""Deterministic fraud screening agent."""

from apps.agents.agents.base import BaseAgent
from apps.agents.domain import fraud_screen


class FraudAgent(BaseAgent):
    name = "fraud"
    output_key = "fraud_analysis"
    prompt_name = "fraud"
    critical = False

    def analyze(self, context):
        return fraud_screen(
            {
                "claim": context.get("claim") or {},
                "documents": context.get("documents") or [],
            },
            context["prior"].get("document_analysis") or {},
        )
