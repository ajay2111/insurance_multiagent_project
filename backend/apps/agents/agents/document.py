"""Document analysis agent: reviews extracted pages, no OCR, no DB writes."""

from apps.agents.agents.base import BaseAgent
from apps.agents.domain import document_review


class DocumentAgent(BaseAgent):
    name = "document"
    output_key = "document_analysis"
    prompt_name = "document"
    critical = True

    def analyze(self, context):
        return document_review(
            {
                "claim": context.get("claim") or {},
                "documents": context.get("documents") or [],
            }
        )
