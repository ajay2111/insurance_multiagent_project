import os

from pypdf import PdfReader

from .base import (
    BaseExtractor,
    ExtractionResult,
    PageContent,
    PermanentDocumentError,
)

MAX_METADATA_LENGTH = 255


def _clean_metadata_value(value):
    if not value:
        return ""
    return str(value)[:MAX_METADATA_LENGTH]


class PdfExtractor(BaseExtractor):
    """PDF text extraction using pypdf (pure Python, actively maintained)."""

    mime_types = ("application/pdf",)

    def extract(self, file_path: str) -> ExtractionResult:
        if not file_path or not os.path.exists(file_path):
            raise PermanentDocumentError("Document file is missing.")

        if os.path.getsize(file_path) == 0:
            raise PermanentDocumentError("Document file is empty.")

        try:
            reader = PdfReader(file_path, strict=False)
        except Exception as exc:
            raise PermanentDocumentError(
                "Document is corrupted or not a valid PDF."
            ) from exc

        try:
            was_encrypted = bool(reader.is_encrypted)
            if was_encrypted:
                try:
                    unlocked = reader.decrypt("")
                except Exception:
                    unlocked = 0
                if not unlocked:
                    raise PermanentDocumentError(
                        "Document is encrypted and cannot be read."
                    )

            pages = []
            for page_number, page in enumerate(reader.pages, start=1):
                try:
                    text = page.extract_text() or ""
                except Exception:
                    text = ""
                pages.append(PageContent(page_number=page_number, text=text.strip()))
        except PermanentDocumentError:
            raise
        except Exception as exc:
            raise PermanentDocumentError(
                "Document is corrupted or cannot be read."
            ) from exc

        if not pages:
            raise PermanentDocumentError("Document has no pages.")

        if not any(page.text for page in pages):
            raise PermanentDocumentError(
                "Document contains no extractable text (OCR is not supported)."
            )

        info = reader.metadata
        metadata = {
            "page_count": len(pages),
            "pdf_version": _clean_metadata_value(getattr(reader, "pdf_header", "")),
            "producer": _clean_metadata_value(getattr(info, "producer", "")),
            "creator": _clean_metadata_value(getattr(info, "creator", "")),
            "encrypted": was_encrypted,
        }

        return ExtractionResult(pages=tuple(pages), metadata=metadata)
