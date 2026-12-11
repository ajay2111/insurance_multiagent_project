"""HTML loader implemented with the standard library.

This proves the loader registry is genuinely extensible without adding a new
runtime dependency. DOCX and XLSX loaders follow the same contract.
"""

from html.parser import HTMLParser

from apps.rag.errors import PermanentIngestionError
from apps.rag.loaders.base import (
    BaseLoader,
    NormalizedDocument,
    SourceDocument,
    SourcePage,
)

_BLOCK_TAGS = {
    "p",
    "div",
    "br",
    "li",
    "tr",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "section",
    "article",
    "table",
}
_SKIP_TAGS = {"script", "style", "noscript", "template"}


class _HtmlTextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self._parts = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
        elif tag in _BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag):
        if tag in _SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
        elif tag in _BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data):
        if not self._skip_depth and data:
            self._parts.append(data)

    def text(self):
        return "".join(self._parts)


class HtmlLoader(BaseLoader):
    mime_types = ("text/html", "application/xhtml+xml")
    document_type = "html"

    def load(self, source: SourceDocument) -> NormalizedDocument:
        if source.pages:
            raw_text = "\n".join(page.text for page in source.pages)
            metadata = {"loader": "phase6_pages"}
        else:
            raw_text, metadata = self._read_file(source)

        parser = _HtmlTextExtractor()
        parser.feed(raw_text)
        parser.close()

        normalized = self._normalize_pages(
            [SourcePage(page_number=1, text=parser.text())]
        )
        if not normalized:
            raise PermanentIngestionError("Document contains no extractable text.")

        metadata["page_count"] = len(normalized)
        return NormalizedDocument(
            pages=normalized,
            metadata=metadata,
            document_type=self.document_type,
        )

    def _read_file(self, source):
        if not source.file_path:
            raise PermanentIngestionError("Document file is missing.")
        try:
            with open(source.file_path, "r", encoding="utf-8", errors="replace") as fh:
                return fh.read(), {"loader": "html_parser"}
        except OSError as exc:
            raise PermanentIngestionError("Document file is unreadable.") from exc
