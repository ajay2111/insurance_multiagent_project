"""Communication agent: drafts in-app text only; it never sends anything."""

from apps.agents.agents.base import BaseAgent

_MAX_MESSAGE = 1000


class CommunicationAgent(BaseAgent):
    name = "communication"
    output_key = "communication"
    prompt_name = "communication"
    critical = False

    def analyze(self, context):
        prior = context.get("prior") or {}
        decision = prior.get("decision") or {}
        calculations = prior.get("calculations") or {}
        recommendation = decision.get("recommendation", "")

        if recommendation == "REQUEST_INFORMATION":
            customer_message = (
                "Your claim needs additional supporting information before it "
                "can be assessed. Please upload the missing documents."
            )
        elif recommendation == "ESCALATE":
            customer_message = (
                "Your claim is under additional review. No payment decision has "
                "been made yet."
            )
        else:
            payout = calculations.get("recommended_payout", "")
            currency = calculations.get("currency", "")
            customer_message = (
                "Your claim has been reviewed and a payout recommendation has "
                f"been prepared ({payout} {currency}). It is subject to final "
                "human approval."
            )

        underwriter_summary = (
            f"Recommendation: {recommendation or 'UNKNOWN'}. "
            f"Confidence: {decision.get('confidence', 0)}. "
            f"Recommended payout: {calculations.get('recommended_payout', '0.00')} "
            f"{calculations.get('currency', 'USD')}."
        )
        return {
            "customer_message": customer_message[:_MAX_MESSAGE],
            "underwriter_summary": underwriter_summary[:_MAX_MESSAGE],
            "channel": "in_app",
            "sent": False,
        }
