from abc import ABC, abstractmethod
from dataclasses import dataclass


class DocumentProcessingError(Exception):
    """Base class for controlled document-processing failures."""


class PermanentDocumentError(DocumentProcessingError):
    """Failure that will not succeed on retry (corrupt/empty/unsupported file)."""


class RetryableDocumentError(DocumentProcessingError):
    """Transient failure that may succeed on retry."""


@dataclass(frozen=True)
class PageContent:
    page_number: int  # 1-based
    text: str


@dataclass(frozen=True)
class ExtractionResult:
    pages: tuple[PageContent, ...]
    metadata: dict


class BaseExtractor(ABC):
    """
    Interface for a document extractor.

    To add DOCX or OCR support later, implement this class, register the
    extractor for its MIME types in ``apps.claims.extraction`` and keep the
    same return type.
    """

    mime_types: tuple[str, ...] = ()

    @abstractmethod
    def extract(self, file_path: str) -> ExtractionResult:
        """Extract page-level text and metadata from ``file_path``."""
