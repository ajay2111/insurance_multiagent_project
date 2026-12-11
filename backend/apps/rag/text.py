"""Text normalization and hashing helpers used by loaders and chunking."""

import hashlib
import re
import unicodedata

# Control characters except tab and newline.
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_INLINE_WHITESPACE = re.compile(r"[ \t\f\v]+")
_MANY_NEWLINES = re.compile(r"\n{3,}")


def clean_text(value):
    """
    Normalize extracted text without changing its meaning.

    * Unicode NFKC normalization
    * consistent newlines
    * control characters removed
    * runs of inline whitespace collapsed
    * per-line trimming and blank-line collapsing
    """
    if value is None:
        return ""

    text = unicodedata.normalize("NFKC", str(value))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS.sub("", text)
    text = _INLINE_WHITESPACE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _MANY_NEWLINES.sub("\n\n", text)
    return text.strip()


def content_hash(text):
    """Stable SHA-256 hash of normalized text."""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def stable_chunk_id(*, tenant_id, document_id, page_number, chunk_index, content_hash_value):
    """
    Deterministic chunk identifier.

    The same document content, page and position always produce the same ID, so
    re-ingestion updates existing vectors instead of duplicating them.
    """
    material = (
        f"{tenant_id}:{document_id}:{page_number}:"
        f"{chunk_index}:{content_hash_value}"
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()
