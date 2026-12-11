"""Read-only, tenant-scoped data access for the agent layer.

Agents never touch Django models directly. They receive plain dictionaries
from these repositories, which always scope by the server-resolved tenant and
claim. There are no write methods here.
"""

from apps.claims.models import Claim, ClaimDocumentPage
from apps.rag.vectorstore.base import tenant_key

_MAX_PAGE_CHARS = 4000


class ClaimRepository:
    """Snapshot of the claim and its extracted document pages."""

    def __init__(self, tenant, claim_id):
        self.tenant = tenant
        self.claim_id = claim_id
        self._claim = None

    def get_claim(self):
        if self._claim is None:
            self._claim = (
                Claim.objects.for_tenant(self.tenant)
                .filter(id=self.claim_id)
                .only(
                    "id",
                    "tenant_id",
                    "claim_number",
                    "claim_amount",
                    "status",
                    "customer_id",
                    "created_at",
                )
                .first()
            )
        return self._claim

    def exists(self):
        return self.get_claim() is not None

    def snapshot(self):
        claim = self.get_claim()
        if claim is None:
            return {"claim": None, "documents": []}

        pages = (
            ClaimDocumentPage.objects.filter(
                document__claim__tenant_id=tenant_key(self.tenant),
                document__claim_id=claim.id,
            )
            .order_by("document_id", "page_number")
            .values(
                "document_id",
                "page_number",
                "text",
                "char_count",
                "document__original_name",
                "document__mime_type",
                "document__status",
            )
        )

        documents = {}
        for page in pages:
            document_id = page["document_id"]
            entry = documents.setdefault(
                document_id,
                {
                    "id": document_id,
                    "name": page["document__original_name"] or "",
                    "mime_type": page["document__mime_type"] or "",
                    "status": page["document__status"],
                    "pages": [],
                },
            )
            text = (page["text"] or "").strip()
            entry["pages"].append(
                {
                    "page_number": page["page_number"],
                    "text": text[:_MAX_PAGE_CHARS],
                    "char_count": page["char_count"] or len(text),
                    "truncated": len(text) > _MAX_PAGE_CHARS,
                }
            )

        return {
            "claim": {
                "id": claim.id,
                "claim_number": claim.claim_number,
                "amount": str(claim.claim_amount),
                "status": claim.status,
            },
            "documents": list(documents.values()),
        }
