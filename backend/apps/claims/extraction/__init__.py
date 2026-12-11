from .base import (
    BaseExtractor,
    DocumentProcessingError,
    ExtractionResult,
    PageContent,
    PermanentDocumentError,
    RetryableDocumentError,
)
from .pdf import PdfExtractor

# Registry keyed by server-detected MIME type (never client-provided metadata).
_EXTRACTORS: dict[str, BaseExtractor] = {}
for _extractor in (PdfExtractor(),):
    for _mime_type in _extractor.mime_types:
        _EXTRACTORS[_mime_type] = _extractor


def extract_document(file_path: str, mime_type: str) -> ExtractionResult:
    """Dispatch extraction to the extractor registered for ``mime_type``."""
    extractor = _EXTRACTORS.get(mime_type)
    if extractor is None:
        raise PermanentDocumentError("Unsupported document type.")

    return extractor.extract(file_path)


__all__ = [
    "BaseExtractor",
    "DocumentProcessingError",
    "ExtractionResult",
    "PageContent",
    "PermanentDocumentError",
    "RetryableDocumentError",
    "extract_document",
]
