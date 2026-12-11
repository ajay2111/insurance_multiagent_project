"""Deterministic insurance business logic used by the agents.

Pure functions over plain dictionaries: no ORM, no network, no clock. Decimal
is used for every monetary value and results are quantized to cents. Phase 10
domain tools build on the same rules, which keeps agent behaviour reproducible.
"""

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

from django.conf import settings

MONEY_QUANTUM = Decimal("0.01")
DOCUMENT_KEYWORDS = {
    "policy": ("policy", "coverage", "schedule", "endorsement"),
    "estimate": ("estimate", "invoice", "quote", "repair cost", "assessment"),
    "identity": ("licence", "license", "passport", "identity", "id number"),
    "incident": ("police", "incident", "report", "occurred", "description"),
}
SUSPICIOUS_TERMS = ("duplicate", "altered", "forged", "fabricated", "staged")


class DomainError(Exception):
    """Invalid domain input (for example an unparseable amount)."""


def money(value):
    try:
        decimal = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise DomainError("Invalid monetary value.") from exc
    if not decimal.is_finite():
        raise DomainError("Invalid monetary value.")
    return decimal.quantize(MONEY_QUANTUM, rounding=ROUND_HALF_UP)


def _setting_money(name, default):
    return money(getattr(settings, name, default))


def deductible():
    return _setting_money("AGENT_DEFAULT_DEDUCTIBLE", "500.00")


def coverage_limit():
    return _setting_money("AGENT_COVERAGE_LIMIT", "25000.00")


def approval_threshold():
    return _setting_money("AGENT_APPROVAL_THRESHOLD", "10000.00")


def calculate_payout(requested, *, deductible_amount=None, limit=None):
    requested = money(requested)
    deductible_amount = (
        money(deductible_amount) if deductible_amount is not None else deductible()
    )
    limit = money(limit) if limit is not None else coverage_limit()
    if requested < 0 or deductible_amount < 0 or limit < 0:
        raise DomainError("Monetary values cannot be negative.")

    after_deductible = requested - deductible_amount
    recommended = min(max(after_deductible, Decimal("0.00")), limit)
    return {
        "requested_amount": str(money(requested)),
        "deductible": str(money(deductible_amount)),
        "coverage_limit": str(money(limit)),
        "recommended_payout": str(money(recommended)),
        "currency": "USD",
        "within_coverage": requested <= limit,
        "rule_ids": ["CALC_DEDUCTIBLE_V1", "CALC_COVERAGE_CAP_V1"],
    }


def _all_text(documents):
    return "\n".join(
        page["text"]
        for document in documents
        for page in document.get("pages", [])
        if page.get("text")
    ).lower()


def document_review(snapshot):
    claim = snapshot.get("claim") or {}
    documents = snapshot.get("documents") or []
    text = _all_text(documents)

    page_count = sum(len(document.get("pages", [])) for document in documents)
    missing = []
    if not documents:
        missing.append("No claim documents were provided.")
    else:
        for label, terms in DOCUMENT_KEYWORDS.items():
            if not any(term in text for term in terms):
                missing.append(f"No {label} evidence was detected.")

    inconsistencies = []
    for document in documents:
        numbers = [
            page.get("page_number") for page in document.get("pages", [])
        ]
        if len(numbers) != len(set(numbers)):
            inconsistencies.append(
                f"Document {document.get('id')} repeats page numbers."
            )
        seen = set()
        for page in document.get("pages", []):
            normalized = " ".join((page.get("text") or "").split()).lower()
            if not normalized:
                inconsistencies.append(
                    f"Document {document.get('id')} page "
                    f"{page.get('page_number')} is empty."
                )
                continue
            if normalized in seen:
                inconsistencies.append(
                    f"Document {document.get('id')} contains duplicate page text."
                )
            seen.add(normalized)

    facts = {
        "claim_number": claim.get("claim_number", ""),
        "claimed_amount": claim.get("amount", ""),
        "document_count": len(documents),
        "page_count": page_count,
        "document_types": sorted(
            {document.get("mime_type") or "unknown" for document in documents}
        ),
    }
    summary = (
        f"{len(documents)} document(s) with {page_count} page(s) were reviewed. "
        f"{len(missing)} information gap(s) and "
        f"{len(inconsistencies)} inconsistency(ies) were detected."
    )
    return {
        "documents": [
            {
                "id": document.get("id"),
                "name": document.get("name", ""),
                "status": document.get("status", ""),
                "pages": len(document.get("pages", [])),
            }
            for document in documents
        ],
        "missing_information": missing,
        "inconsistencies": inconsistencies,
        "extracted_facts": facts,
        "summary": summary,
    }


def fraud_screen(snapshot, document_analysis):
    claim = snapshot.get("claim") or {}
    amount = money(claim.get("amount") or "0")
    text = _all_text(snapshot.get("documents") or [])

    score = 0
    flags = []
    if not snapshot.get("documents"):
        score += 25
        flags.append("NO_DOCUMENTS")
    if amount >= Decimal("10000") and amount % Decimal("1000") == 0:
        score += 10
        flags.append("ROUND_AMOUNT")
    if amount >= Decimal("50000"):
        score += 10
        flags.append("HIGH_VALUE")
    if amount > coverage_limit():
        score += 20
        flags.append("ABOVE_COVERAGE_LIMIT")
    if any(term in text for term in SUSPICIOUS_TERMS):
        score += 25
        flags.append("SUSPICIOUS_LANGUAGE")
    if any(
        "duplicate" in item.lower()
        for item in document_analysis.get("inconsistencies", [])
    ):
        score += 15
        flags.append("DUPLICATE_CONTENT")
    if document_analysis.get("missing_information"):
        score += min(10, 5 * len(document_analysis["missing_information"]))
        flags.append("MISSING_INFORMATION")

    score = max(0, min(100, score))
    if score >= 70:
        level = "HIGH"
    elif score >= 40:
        level = "MEDIUM"
    else:
        level = "LOW"
    return {
        "score": score,
        "level": level,
        "flags": flags,
        "summary": (
            f"Fraud screening score {score}/100 ({level}) with "
            f"{len(flags)} indicator(s)."
        ),
    }


def risk_assess(snapshot, document_analysis, fraud_analysis, rag_evidence):
    claim = snapshot.get("claim") or {}
    amount = money(claim.get("amount") or "0")
    limit = coverage_limit()
    ratio = float(min(amount / limit, Decimal("2"))) if limit else 2.0

    score = round(min(ratio, 1.0) * 40, 2)
    reasons = []
    if ratio >= 0.8:
        reasons.append("Claimed amount is close to or above the coverage limit.")
    if fraud_analysis.get("level") == "HIGH":
        score += 35
        reasons.append("Fraud screening returned a high score.")
    elif fraud_analysis.get("level") == "MEDIUM":
        score += 20
        reasons.append("Fraud screening returned a medium score.")
    missing = len(document_analysis.get("missing_information") or [])
    if missing:
        score += min(15, 5 * missing)
        reasons.append("Claim evidence has information gaps.")
    if not rag_evidence.get("grounded", False):
        score += 10
        reasons.append("No grounded policy evidence was retrieved.")
    if not document_analysis.get("document_count") and not snapshot.get(
        "documents"
    ):
        score += 10
        reasons.append("No documents are attached to the claim.")

    score = round(max(0.0, min(100.0, score)), 2)
    if score >= 65:
        level = "HIGH"
    elif score >= 35:
        level = "MEDIUM"
    else:
        level = "LOW"
    if not reasons:
        reasons.append("No elevated risk indicators were found.")
    return {
        "score": score,
        "level": level,
        "reasons": reasons,
        "summary": f"Risk score {score}/100 ({level}).",
    }


RECOMMEND_APPROVE = "RECOMMEND_APPROVE"
ESCALATE = "ESCALATE"
REQUEST_INFORMATION = "REQUEST_INFORMATION"


def decide(calculations, fraud_analysis, risk_assessment, rag_evidence, document_analysis):
    recommendation = RECOMMEND_APPROVE
    reasons = []
    evidence = []
    payout = money(calculations.get("recommended_payout") or "0")

    if fraud_analysis.get("level") == "HIGH":
        recommendation = ESCALATE
        reasons.append("High fraud screening score requires manual review.")
    elif risk_assessment.get("level") == "HIGH":
        recommendation = ESCALATE
        reasons.append("High overall risk requires manual review.")
    elif not calculations.get("within_coverage", False):
        recommendation = ESCALATE
        reasons.append("Requested amount exceeds the coverage limit.")
    elif not document_analysis.get("document_count") and not document_analysis.get(
        "documents"
    ):
        recommendation = REQUEST_INFORMATION
        reasons.append("No documents are available for assessment.")
    elif len(document_analysis.get("missing_information") or []) >= 2:
        recommendation = REQUEST_INFORMATION
        reasons.append("Supporting documents or information are missing.")
    elif payout <= Decimal("0.00"):
        recommendation = REQUEST_INFORMATION
        reasons.append("The calculated payout is zero; clarify the claim scope.")

    if calculations.get("rule_ids"):
        evidence.extend(calculations["rule_ids"])
    for citation in rag_evidence.get("citations", []):
        if citation.get("citation_id"):
            evidence.append(f"RAG:{citation['citation_id']}")
    for flag in fraud_analysis.get("flags", []):
        evidence.append(f"FRAUD:{flag}")

    confidence = 0.9
    if not rag_evidence.get("grounded", False):
        confidence -= 0.15
    if document_analysis.get("missing_information"):
        confidence -= 0.1
    if fraud_analysis.get("level") == "MEDIUM":
        confidence -= 0.15
    elif fraud_analysis.get("level") == "HIGH":
        confidence -= 0.3
    if risk_assessment.get("level") == "HIGH":
        confidence -= 0.1
    confidence = round(max(0.1, min(0.95, confidence)), 2)

    threshold = approval_threshold()
    approval_required = (
        payout >= threshold
        or recommendation == ESCALATE
        or fraud_analysis.get("level") != "LOW"
        or risk_assessment.get("level") == "HIGH"
    )

    if recommendation == RECOMMEND_APPROVE:
        explanation = (
            f"Recommend approval of {calculations['recommended_payout']} "
            f"{calculations.get('currency', 'USD')} subject to human review."
        )
    elif recommendation == ESCALATE:
        explanation = "Recommend escalation to a human underwriter."
    else:
        explanation = (
            "Request additional information before a payout recommendation."
        )

    return {
        "recommendation": recommendation,
        "confidence": confidence,
        "reasons": reasons,
        "evidence": evidence,
        "approval_required": approval_required,
        "recommendation_only": True,
        "explanation": explanation,
    }
