"""
Deterministic, page-aware recursive character chunking.

The splitter mirrors the behaviour of LangChain's recursive character splitter
but is implemented locally to keep the ingestion path dependency-light and
fully deterministic in tests.
"""

from dataclasses import dataclass, field

from apps.rag.errors import PermanentIngestionError
from apps.rag.text import content_hash, stable_chunk_id

DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", "")


@dataclass(frozen=True)
class ChunkingConfig:
    chunk_size: int = 1000
    chunk_overlap: int = 150
    separators: tuple[str, ...] = DEFAULT_SEPARATORS

    def __post_init__(self):
        if self.chunk_size <= 0:
            raise PermanentIngestionError("Chunk size must be greater than zero.")
        if self.chunk_overlap < 0:
            raise PermanentIngestionError("Chunk overlap cannot be negative.")
        if self.chunk_overlap >= self.chunk_size:
            raise PermanentIngestionError(
                "Chunk overlap must be smaller than the chunk size."
            )
        if not self.separators:
            raise PermanentIngestionError("At least one chunk separator is required.")


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    chunk_index: int
    page_number: int
    text: str
    char_count: int
    content_hash: str

    def as_metadata(self):
        return {
            "chunk_id": self.chunk_id,
            "chunk_index": self.chunk_index,
            "page_number": self.page_number,
            "char_count": self.char_count,
            "content_hash": self.content_hash,
        }


@dataclass(frozen=True)
class ChunkingResult:
    chunks: tuple[TextChunk, ...]
    duplicates_removed: int = 0
    config: dict = field(default_factory=dict)


class RecursiveCharacterTextSplitter:
    """Split text recursively by separators, then merge with overlap."""

    def __init__(self, chunk_size=1000, chunk_overlap=150, separators=None):
        self.config = ChunkingConfig(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=tuple(separators or DEFAULT_SEPARATORS),
        )

    def split_text(self, text):
        text = (text or "").strip()
        if not text:
            return []
        if len(text) <= self.config.chunk_size:
            return [text]

        pieces = self._split_recursive(text, list(self.config.separators))
        return self._merge(pieces)

    def _split_recursive(self, text, separators):
        size = self.config.chunk_size
        text = text.strip()
        if not text:
            return []
        if len(text) <= size:
            return [text]

        if not separators:
            return [
                text[start : start + size]
                for start in range(0, len(text), size)
            ]

        separator = separators[0]
        remaining = separators[1:]
        if separator == "":
            return [
                text[start : start + size]
                for start in range(0, len(text), size)
            ]

        if separator not in text:
            return self._split_recursive(text, remaining)

        pieces = []
        for part in text.split(separator):
            part = part.strip()
            if not part:
                continue
            if len(part) <= size:
                pieces.append(part)
            else:
                pieces.extend(self._split_recursive(part, remaining))
        return pieces

    def _merge(self, pieces):
        size = self.config.chunk_size
        overlap = self.config.chunk_overlap
        chunks = []
        current = ""

        for piece in pieces:
            piece = piece.strip()
            if not piece:
                continue

            if not current:
                current = piece
                continue

            # +1 accounts for the single joining space.
            if len(current) + 1 + len(piece) <= size:
                current = f"{current} {piece}"
                continue

            chunks.append(current)

            if overlap:
                available = size - len(piece) - 1
                tail = current[-overlap:] if available > 0 else ""
                tail = tail[-available:] if available > 0 else ""
                current = f"{tail} {piece}".strip() if tail else piece
            else:
                current = piece

        if current:
            chunks.append(current)

        return [chunk for chunk in chunks if chunk.strip()]


def build_document_chunks(
    *,
    tenant_id,
    document_id,
    claim_id,
    document_type,
    pages,
    config: ChunkingConfig,
    embedding_model="",
):
    """
    Build page-aware, deduplicated chunks with stable IDs.

    ``pages`` is an iterable of objects exposing ``page_number`` and ``text``.
    Chunks never span pages, so every chunk keeps an exact page citation.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        separators=config.separators,
    )

    chunks = []
    seen_hashes = set()
    duplicates_removed = 0
    chunk_index = 0

    for page in pages:
        for piece in splitter.split_text(page.text):
            hashed = content_hash(piece)
            if hashed in seen_hashes:
                duplicates_removed += 1
                continue
            seen_hashes.add(hashed)

            chunk_id = stable_chunk_id(
                tenant_id=tenant_id,
                document_id=document_id,
                page_number=page.page_number,
                chunk_index=chunk_index,
                content_hash_value=hashed,
            )
            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    chunk_index=chunk_index,
                    page_number=page.page_number,
                    text=piece,
                    char_count=len(piece),
                    content_hash=hashed,
                )
            )
            chunk_index += 1

    metadata = {
        "document_type": document_type,
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "embedding_model": embedding_model,
    }
    return ChunkingResult(
        chunks=tuple(chunks),
        duplicates_removed=duplicates_removed,
        config=metadata,
    )
