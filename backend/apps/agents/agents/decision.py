"""Decision agent: deterministic recommendation, never an executed action."""

from apps.agents.agents.base import BaseAgent
from apps.agents.domain import decide


class DecisionAgent(BaseAgent):
    name = "decision"
    output_key = "decision"
    prompt_name = "decision"
    critical = True

    def analyze(self, context):
        prior = context.get("prior") or {}
        return decide(
            prior.get("calculations") or {},
            prior.get("fraud_analysis") or {},
            prior.get("risk_assessment") or {},
            prior.get("rag_evidence") or {},
            prior.get("document_analysis") or {},
        )
