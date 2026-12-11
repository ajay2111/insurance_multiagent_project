"""Schema validation for agent outputs.

Agents and, later, LLM structured outputs must pass these checks before their
results can influence a recommendation.
"""

VALID_LEVELS = {"LOW", "MEDIUM", "HIGH", "UNKNOWN"}
VALID_RECOMMENDATIONS = {
    "RECOMMEND_APPROVE",
    "ESCALATE",
    "REQUEST_INFORMATION",
}


class AgentOutputError(Exception):
    """An agent produced an output that violates its schema."""


def _mapping(payload):
    if not isinstance(payload, dict):
        raise AgentOutputError("Agent output must be an object.")
    return payload


def _require(payload, key):
    if key not in payload:
        raise AgentOutputError(f"Agent output is missing '{key}'.")
    return payload[key]


def _require_str(payload, key, *, allow_blank=False):
    value = _require(payload, key)
    if not isinstance(value, str):
        raise AgentOutputError(f"'{key}' must be a string.")
    if not allow_blank and not value.strip():
        raise AgentOutputError(f"'{key}' cannot be blank.")
    return value


def _require_number(payload, key, *, minimum=None, maximum=None):
    value = _require(payload, key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AgentOutputError(f"'{key}' must be a number.")
    if minimum is not None and value < minimum:
        raise AgentOutputError(f"'{key}' is below the minimum.")
    if maximum is not None and value > maximum:
        raise AgentOutputError(f"'{key}' is above the maximum.")
    return value


def _require_list(payload, key):
    value = _require(payload, key)
    if not isinstance(value, list):
        raise AgentOutputError(f"'{key}' must be a list.")
    return value


def _require_bool(payload, key):
    value = _require(payload, key)
    if not isinstance(value, bool):
        raise AgentOutputError(f"'{key}' must be a boolean.")
    return value


def validate_document_analysis(payload):
    _mapping(payload)
    _require_list(payload, "documents")
    _require_list(payload, "missing_information")
    _require_list(payload, "inconsistencies")
    facts = _require(payload, "extracted_facts")
    if not isinstance(facts, dict):
        raise AgentOutputError("'extracted_facts' must be an object.")
    _require_str(payload, "summary")
    return payload


def validate_rag_evidence(payload):
    _mapping(payload)
    _require_bool(payload, "grounded")
    _require_bool(payload, "no_answer")
    _require_list(payload, "citations")
    _require_str(payload, "answer", allow_blank=True)
    if payload["grounded"] and not payload["citations"]:
        raise AgentOutputError("A grounded answer requires citations.")
    return payload


def validate_fraud_analysis(payload):
    _mapping(payload)
    _require_number(payload, "score", minimum=0, maximum=100)
    level = _require_str(payload, "level")
    if level not in VALID_LEVELS:
        raise AgentOutputError("Invalid fraud level.")
    _require_list(payload, "flags")
    _require_str(payload, "summary")
    return payload


def validate_risk_assessment(payload):
    _mapping(payload)
    level = _require_str(payload, "level")
    if level not in VALID_LEVELS:
        raise AgentOutputError("Invalid risk level.")
    _require_number(payload, "score", minimum=0, maximum=100)
    _require_list(payload, "reasons")
    _require_str(payload, "summary")
    return payload


def validate_calculations(payload):
    _mapping(payload)
    for key in (
        "requested_amount",
        "deductible",
        "coverage_limit",
        "recommended_payout",
    ):
        _require_str(payload, key)
    _require_str(payload, "currency")
    _require_bool(payload, "within_coverage")
    _require_list(payload, "rule_ids")
    return payload


def validate_decision(payload):
    _mapping(payload)
    recommendation = _require_str(payload, "recommendation")
    if recommendation not in VALID_RECOMMENDATIONS:
        raise AgentOutputError("Invalid decision recommendation.")
    _require_number(payload, "confidence", minimum=0, maximum=1)
    _require_list(payload, "reasons")
    _require_list(payload, "evidence")
    _require_bool(payload, "approval_required")
    _require_bool(payload, "recommendation_only")
    _require_str(payload, "explanation", allow_blank=True)
    if not payload["recommendation_only"]:
        raise AgentOutputError("Agents may only produce recommendations.")
    return payload


def validate_communication(payload):
    _mapping(payload)
    _require_str(payload, "customer_message", allow_blank=True)
    _require_str(payload, "underwriter_summary")
    _require_str(payload, "channel")
    if payload["channel"] != "in_app":
        raise AgentOutputError("Only in-app drafts are allowed in this phase.")
    _require_bool(payload, "sent")
    if payload["sent"]:
        raise AgentOutputError("Agents must never send communications.")
    return payload


VALIDATORS = {
    "document_analysis": validate_document_analysis,
    "rag_evidence": validate_rag_evidence,
    "fraud_analysis": validate_fraud_analysis,
    "risk_assessment": validate_risk_assessment,
    "calculations": validate_calculations,
    "decision": validate_decision,
    "communication": validate_communication,
}


def validate_agent_output(key, payload):
    validator = VALIDATORS.get(key)
    if validator is None:
        raise AgentOutputError(f"Unknown agent output '{key}'.")
    return validator(payload)
