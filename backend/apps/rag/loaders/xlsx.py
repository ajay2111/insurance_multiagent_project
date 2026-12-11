"""XLSX loader placeholder.

Kept as a registered, typed extension point for Phase 8+; parsing requires an
XLSX library such as ``openpyxl`` and is out of scope for Phase 7.
"""

from apps.rag.errors import PermanentIngestionError
from apps.rag.loaders.base import BaseLoader, SourceDocument


class XlsxLoader(BaseLoader):
    mime_types = (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    document_type = "xlsx"

    def load(self, source: SourceDocument):
        raise PermanentIngestionError(
            "XLSX ingestion is not implemented yet."
        )
