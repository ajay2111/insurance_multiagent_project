"""Vector store abstraction with tenant-aware collection naming."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from django.conf import settings

from apps.rag.errors import VectorStoreError

_REQUIRED_PAYLOAD_FIELDS = (
    "tenant_id",
    "claim_id",
    "document_id",
    "chunk_id",
    "page_number",
    "document_type",
    "embedding_model",
    "created_at",
)


def tenant_key(tenant):
    """Resolve a tenant instance/UUID to a canonical string, never from input."""
    if tenant is None:
        raise VectorStoreError("Tenant context is required.")
    tenant_id = getattr(tenant, "id", tenant)
    if not tenant_id:
        raise VectorStoreError("Tenant context is required.")
    return str(tenant_id)


def collection_name_for(tenant):
    """
    One physical collection per tenant.

    This is the primary isolation boundary; every query additionally filters on
    ``tenant_id`` as defence in depth.
    """
    prefix = getattr(settings, "RAG_COLLECTION_PREFIX", "rag_")
    raw = tenant_key(tenant).replace("-", "").lower()
    if not raw.isalnum():
        raise VectorStoreError("Invalid tenant identifier for vector storage.")
    name = f"{prefix}{raw}"
    if len(name) > 255:
        raise VectorStoreError("Vector collection name is too long.")
    return name


@dataclass(frozen=True)
class VectorPoint:
    id: str
    vector: list
    payload: dict


@dataclass(frozen=True)
class SearchHit:
    id: str
    score: float
    payload: dict


class BaseVectorStore(ABC):
    @abstractmethod
    def ensure_collection(self, tenant, dimension):
        """Create the tenant collection or validate its dimension."""

    @abstractmethod
    def upsert(self, tenant, points):
        """Insert or update points (idempotent by point ID)."""

    @abstractmethod
    def delete_points(self, tenant, point_ids):
        """Delete specific point IDs inside the tenant collection."""

    @abstractmethod
    def delete_document(self, tenant, document_id):
        """Delete every point belonging to one document."""

    @abstractmethod
    def list_document_point_ids(self, tenant, document_id):
        """Return the point IDs currently indexed for a document."""

    @abstractmethod
    def search(
        self,
        tenant,
        vector,
        *,
        limit=10,
        claim_id=None,
        document_id=None,
        page_number=None,
        score_threshold=None,
    ):
        """Similarity search restricted to the tenant and optional metadata."""

    @abstractmethod
    def count(self, tenant, *, claim_id=None, document_id=None):
        """Count points, always scoped to the tenant."""

    @abstractmethod
    def delete_collection(self, tenant):
        """Drop the tenant collection (used by tests and tenant offboarding)."""

    def close(self):  # pragma: no cover - optional hook
        pass

    @staticmethod
    def validate_points(tenant, points):
        expected = tenant_key(tenant)
        for point in points:
            if not point.id:
                raise VectorStoreError("Vector point is missing an ID.")
            if not point.vector:
                raise VectorStoreError("Vector point is missing an embedding.")
            payload = point.payload or {}
            missing = [f for f in _REQUIRED_PAYLOAD_FIELDS if f not in payload]
            if missing:
                raise VectorStoreError(
                    "Vector point payload is missing required metadata."
                )
            # Prevent metadata spoofing: the tenant must match the collection.
            if str(payload.get("tenant_id")) != expected:
                raise VectorStoreError(
                    "Vector point tenant does not match the tenant context."
                )
