"""DOCX loader placeholder.

The loader contract and registry entry exist so DOCX support can be added
without touching the ingestion pipeline. Actual parsing needs a DOCX library
(for example ``python-docx``) and is intentionally out of scope for Phase 7,
where PDF is the supported format.
"""

from apps.rag.errors import PermanentIngestionError
from apps.rag.loaders.base import BaseLoader, SourceDocument


class DocxLoader(BaseLoader):
    mime_types = (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
    document_type = "docx"

    def load(self, source: SourceDocument):
        raise PermanentIngestionError(
            "DOCX ingestion is not implemented yet."
        )
