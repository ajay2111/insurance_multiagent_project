"""Loader interfaces for turning stored documents into normalized text."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from apps.rag.text import clean_text


@dataclass(frozen=True)
class SourcePage:
    page_number: int
    text: str


@dataclass(frozen=True)
class SourceDocument:
    """
    Immutable input for a loader.

    ``pages`` contains text already extracted by Phase 6 when available, so PDFs
    are not parsed twice. Loaders may fall back to ``file_path`` for formats that
    Phase 6 does not extract yet.
    """

    document_id: int
    claim_id: int
    tenant_id: str
    mime_type: str
    original_name: str = ""
    file_path: str | None = None
    pages: tuple[SourcePage, ...] = ()


@dataclass(frozen=True)
class NormalizedPage:
    page_number: int
    text: str


@dataclass(frozen=True)
class NormalizedDocument:
    pages: tuple[NormalizedPage, ...]
    metadata: dict = field(default_factory=dict)
    document_type: str = "unknown"


class BaseLoader(ABC):
    """
    Extensible loader contract.

    New formats (DOCX, XLSX, HTML, OCR) implement this class and register it in
    ``apps.rag.loaders``. Loaders must return normalized text and never expose
    filesystem paths to callers.
    """

    mime_types: tuple[str, ...] = ()
    document_type: str = "unknown"

    @abstractmethod
    def load(self, source: SourceDocument) -> NormalizedDocument:
        """Return normalized pages for ``source``."""

    def _normalize_pages(self, pages):
        normalized = []
        for page in pages:
            text = clean_text(page.text)
            if text:
                normalized.append(
                    NormalizedPage(page_number=page.page_number, text=text)
                )
        return tuple(normalized)
