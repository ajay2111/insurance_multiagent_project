"""Retrieval-augmented evidence agent built on the Phase 8 engine."""

import logging

from apps.agents.agents.base import BaseAgent
from apps.rag.errors import RetrievalError
from apps.rag.retrieval import RetrievalEngine

logger = logging.getLogger("apps.agents.rag")


class RAGAgent(BaseAgent):
    name = "rag"
    output_key = "rag_evidence"
    prompt_name = "rag"
    critical = False

    def analyze(self, context):
        claim = context.get("claim") or {}
        question = (context.get("question") or "").strip()
        if not question:
            question = (
                f"claim {claim.get('claim_number', '')} policy coverage terms"
            )

        try:
            result = RetrievalEngine().search(
                context["tenant"],
                question,
                claim_id=claim.get("id"),
            )
        except RetrievalError:
            logger.warning(
                "agent_rag_retrieval_failed tenant_id=%s claim_id=%s",
                context.get("tenant_id"),
                claim.get("id"),
            )
            return {
                "grounded": False,
                "no_answer": True,
                "citations": [],
                "answer": "",
                "retrieval": {"error": "retrieval_unavailable"},
            }

        citations = [
            {
                "citation_id": citation["citation_id"],
                "chunk_id": citation["chunk_id"],
                "document_id": citation["document_id"],
                "document_name": citation["document_name"],
                "page_number": citation["page_number"],
                "score": citation["score"],
            }
            for citation in result.citations
        ]
        grounded = bool(citations) and not result.no_answer
        answer = ""
        if grounded:
            names = sorted(
                {
                    f"{citation['document_name'] or 'document'} p.{citation['page_number']}"
                    for citation in citations
                }
            )
            answer = (
                f"Grounded policy evidence was retrieved from {len(citations)} "
                f"passage(s): {', '.join(names[:5])}."
            )
        return {
            "grounded": grounded,
            "no_answer": bool(result.no_answer),
            "citations": citations,
            "answer": answer,
            "retrieval": {
                "strategy": result.strategy,
                "counts": result.counts,
                "degraded": result.degraded,
                "warnings": result.warnings,
                "no_answer_reason": result.no_answer_reason,
                "timings_ms": result.timings_ms,
            },
        }
