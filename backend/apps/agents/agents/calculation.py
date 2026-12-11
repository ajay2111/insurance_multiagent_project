"""Deterministic payout calculation agent (Decimal money only)."""

from apps.agents.agents.base import AgentExecutionError, BaseAgent
from apps.agents.domain import DomainError, calculate_payout


class CalculationAgent(BaseAgent):
    name = "calculation"
    output_key = "calculations"
    prompt_name = ""
    critical = True

    def analyze(self, context):
        claim = context.get("claim") or {}
        try:
            return calculate_payout(claim.get("amount") or "0")
        except DomainError as exc:
            raise AgentExecutionError(
                "Claim amount is not a valid monetary value.",
                code="invalid_amount",
            ) from exc
