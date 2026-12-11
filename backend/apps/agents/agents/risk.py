"""Deterministic risk assessment agent."""

from apps.agents.agents.base import BaseAgent
from apps.agents.domain import risk_assess


class RiskAgent(BaseAgent):
    name = "risk"
    output_key = "risk_assessment"
    prompt_name = "risk"
    critical = False

    def analyze(self, context):
        return risk_assess(
            {
                "claim": context.get("claim") or {},
                "documents": context.get("documents") or [],
            },
            context["prior"].get("document_analysis") or {},
            context["prior"].get("fraud_analysis") or {},
            context["prior"].get("rag_evidence") or {},
        )
