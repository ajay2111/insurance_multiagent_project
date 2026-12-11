"""PDF loader.

Phase 6 already extracts page text into ``ClaimDocumentPage``; when those rows
exist they are the source of truth and the PDF is not parsed a second time. If
no page rows are available (for example a document stored before Phase 6) the
loader falls back to ``pypdf`` through the Phase 6 extractor.
"""

from apps.claims.extraction import (
    PermanentDocumentError,
    extract_document,
)
from apps.rag.errors import PermanentIngestionError
from apps.rag.loaders.base import (
    BaseLoader,
    NormalizedDocument,
    SourceDocument,
    SourcePage,
)
from apps.rag.text import clean_text


class PdfLoader(BaseLoader):
    mime_types = ("application/pdf",)
    document_type = "pdf"

    def load(self, source: SourceDocument) -> NormalizedDocument:
        if source.pages:
            pages = source.pages
            metadata = {
                "loader": "phase6_pages",
                "page_count": len(pages),
            }
        else:
            pages, metadata = self._extract_from_file(source)

        normalized = self._normalize_pages(
            [SourcePage(page_number=p.page_number, text=p.text) for p in pages]
        )
        if not normalized:
            raise PermanentIngestionError(
                "Document contains no extractable text (OCR is not supported)."
            )

        metadata["page_count"] = len(normalized)
        return NormalizedDocument(
            pages=normalized,
            metadata=metadata,
            document_type=self.document_type,
        )

    def _extract_from_file(self, source):
        if not source.file_path:
            raise PermanentIngestionError("Document file is missing.")

        try:
            result = extract_document(source.file_path, source.mime_type)
        except PermanentDocumentError as exc:
            raise PermanentIngestionError(str(exc)) from exc
        except Exception as exc:  # pragma: no cover - defensive boundary
            raise PermanentIngestionError(
                "Document is corrupted or cannot be read."
            ) from exc

        metadata = dict(result.metadata or {})
        metadata["loader"] = "pypdf"
        pages = [
            SourcePage(
                page_number=page.page_number,
                text=clean_text(page.text),
            )
            for page in result.pages
        ]
        return tuple(pages), metadata
