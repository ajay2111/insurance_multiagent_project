"""Prompt templates for the agent layer.

Prompts are kept separate from business logic. Templates receive only the
minimal, already-computed facts an agent needs, never raw database rows and
never customer personal data.
"""

from dataclasses import dataclass

SYSTEM_PROMPT = (
    "You are an insurance claim analysis assistant. You only rewrite a "
    "deterministic analysis into clear language. You must not invent facts, "
    "amounts, policy clauses, decisions or citations. Return a single JSON "
    "object with the requested field."
)


@dataclass(frozen=True)
class PromptSpec:
    name: str
    template: str
    response_field: str
    max_chars: int = 1200


PROMPTS = {
    "document": PromptSpec(
        "document",
        (
            "Rewrite this deterministic document review summary in neutral, "
            "professional language for an underwriter. Do not add facts.\n"
            "Summary: {summary}\n"
            "Missing information: {missing}\n"
            "Inconsistencies: {inconsistencies}\n"
            'Return {{"narrative": "..."}}.'
        ),
        "narrative",
    ),
    "rag": PromptSpec(
        "rag",
        (
            "Rewrite this grounded evidence summary without adding claims. "
            "Keep every citation identifier.\n"
            "Grounded: {grounded}\n"
            "No answer: {no_answer}\n"
            "Citations: {citations}\n"
            "Summary: {answer}\n"
            'Return {{"narrative": "..."}}.'
        ),
        "narrative",
    ),
    "fraud": PromptSpec(
        "fraud",
        (
            "Rewrite this deterministic fraud screening summary. Do not change "
            "the score, level or flags.\n"
            "Score: {score}\nLevel: {level}\nFlags: {flags}\n"
            'Return {{"narrative": "..."}}.'
        ),
        "narrative",
    ),
    "risk": PromptSpec(
        "risk",
        (
            "Rewrite this deterministic risk assessment summary. Do not change "
            "the score, level or reasons.\n"
            "Score: {score}\nLevel: {level}\nReasons: {reasons}\n"
            'Return {{"narrative": "..."}}.'
        ),
        "narrative",
    ),
    "decision": PromptSpec(
        "decision",
        (
            "Rewrite this deterministic recommendation explanation. Do not "
            "change the recommendation, amount or confidence.\n"
            "Recommendation: {recommendation}\n"
            "Confidence: {confidence}\nReasons: {reasons}\n"
            'Return {{"narrative": "..."}}.'
        ),
        "narrative",
    ),
    "communication": PromptSpec(
        "communication",
        (
            "Draft a short, neutral in-app status message for the customer, "
            "based only on this recommendation: {recommendation}. "
            "Do not promise payment, do not include personal data, and do not "
            "state a final decision.\n"
            'Return {{"narrative": "..."}}.'
        ),
        "narrative",
        700,
    ),
}

NARRATIVE_FIELD = "narrative"


def get_prompt(name):
    try:
        return PROMPTS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown prompt '{name}'.") from exc


def render_prompt(name, **values):
    """Render a prompt template with simple brace substitution.

    JSON braces in the template are escaped as ``{{``/``}}`` so the rendered
    prompt contains a literal JSON skeleton for the model.
    """
    spec = get_prompt(name)
    return spec.template.format(**values)


def missing_for(name, output):
    """Return the required prompt values for an agent output."""
    if name == "document":
        return {
            "summary": output.get("summary", ""),
            "missing": output.get("missing_information", []),
            "inconsistencies": output.get("inconsistencies", []),
        }
    if name == "rag":
        return {
            "grounded": output.get("grounded", False),
            "no_answer": output.get("no_answer", True),
            "citations": [
                citation.get("citation_id")
                for citation in output.get("citations", [])
            ],
            "answer": output.get("answer", ""),
        }
    if name == "fraud":
        return {
            "score": output.get("score", 0),
            "level": output.get("level", "UNKNOWN"),
            "flags": output.get("flags", []),
        }
    if name == "risk":
        return {
            "score": output.get("score", 0),
            "level": output.get("level", "UNKNOWN"),
            "reasons": output.get("reasons", []),
        }
    if name == "decision":
        return {
            "recommendation": output.get("recommendation", ""),
            "confidence": output.get("confidence", 0),
            "reasons": output.get("reasons", []),
        }
    if name == "communication":
        return {"recommendation": output.get("recommendation", "")}
    return {}
