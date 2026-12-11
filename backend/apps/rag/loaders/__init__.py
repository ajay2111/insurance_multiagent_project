"""Loader registry keyed by server-detected MIME type."""

from apps.rag.errors import PermanentIngestionError

from .base import (
    BaseLoader,
    NormalizedDocument,
    NormalizedPage,
    SourceDocument,
    SourcePage,
)
from .docx import DocxLoader
from .html import HtmlLoader
from .pdf import PdfLoader
from .xlsx import XlsxLoader

_LOADERS: dict[str, BaseLoader] = {}
for _loader in (PdfLoader(), DocxLoader(), XlsxLoader(), HtmlLoader()):
    for _mime_type in _loader.mime_types:
        _LOADERS[_mime_type] = _loader


def get_loader(mime_type: str) -> BaseLoader:
    """Return the registered loader for a MIME type or fail permanently."""
    loader = _LOADERS.get((mime_type or "").strip().lower())
    if loader is None:
        raise PermanentIngestionError("Unsupported document type.")
    return loader


def supported_mime_types():
    return tuple(sorted(_LOADERS))


__all__ = [
    "BaseLoader",
    "NormalizedDocument",
    "NormalizedPage",
    "SourceDocument",
    "SourcePage",
    "get_loader",
    "supported_mime_types",
]
