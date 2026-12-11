"""Tests for text normalization and recursive chunking."""

from django.test import SimpleTestCase

from apps.rag.chunking import (
    ChunkingConfig,
    RecursiveCharacterTextSplitter,
    build_document_chunks,
)
from apps.rag.errors import PermanentIngestionError
from apps.rag.text import clean_text, content_hash


class TextCleaningTests(SimpleTestCase):
    def test_normalizes_unicode_whitespace_and_control_characters(self):
        raw = "  Héllo\u00a0\u0000world\r\n\r\n\r\nnext   line  "
        self.assertEqual(clean_text(raw), "Héllo world\n\nnext line")

    def test_handles_none_and_blank_values(self):
        self.assertEqual(clean_text(None), "")
        self.assertEqual(clean_text("   \n\t  "), "")

    def test_content_hash_is_stable(self):
        self.assertEqual(content_hash("abc"), content_hash("abc"))
        self.assertNotEqual(content_hash("abc"), content_hash("abd"))
        self.assertEqual(len(content_hash("abc")), 64)


class RecursiveChunkingTests(SimpleTestCase):
    def _config(self, **overrides):
        values = {"chunk_size": 100, "chunk_overlap": 20}
        values.update(overrides)
        return ChunkingConfig(**values)

    def test_short_text_returns_single_chunk(self):
        splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=10)
        self.assertEqual(splitter.split_text("short text"), ["short text"])

    def test_long_text_is_split_within_size_limit(self):
        text = " ".join(f"word{i}" for i in range(200))
        splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
        chunks = splitter.split_text(text)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 100 for chunk in chunks))
        # No words are lost (overlap may duplicate partial words).
        self.assertTrue(
            set(text.split()) <= set(" ".join(chunks).split())
        )

    def test_overlap_reuses_content_between_chunks(self):
        text = " ".join(f"word{i}" for i in range(200))
        splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
        chunks = splitter.split_text(text)

        self.assertGreater(len(chunks), 1)
        # Overlap duplicates characters, so total length exceeds the source.
        self.assertGreater(sum(len(chunk) for chunk in chunks), len(text))

    def test_invalid_configuration_is_rejected(self):
        with self.assertRaises(PermanentIngestionError):
            ChunkingConfig(chunk_size=10, chunk_overlap=10)
        with self.assertRaises(PermanentIngestionError):
            ChunkingConfig(chunk_size=0, chunk_overlap=0)
        with self.assertRaises(PermanentIngestionError):
            ChunkingConfig(chunk_size=10, chunk_overlap=-1)

    def test_page_aware_chunks_never_cross_pages(self):
        class Page:
            def __init__(self, number, text):
                self.page_number = number
                self.text = text

        pages = [
            Page(1, "alpha " * 40),
            Page(2, "beta " * 40),
        ]
        result = build_document_chunks(
            tenant_id="tenant-1",
            document_id=7,
            claim_id=3,
            document_type="pdf",
            pages=pages,
            config=self._config(),
        )

        self.assertGreater(len(result.chunks), 2)
        for chunk in result.chunks:
            if chunk.page_number == 1:
                self.assertIn("alpha", chunk.text)
                self.assertNotIn("beta", chunk.text)
            else:
                self.assertIn("beta", chunk.text)
                self.assertNotIn("alpha", chunk.text)

    def test_chunk_ids_are_stable_and_deterministic(self):
        class Page:
            page_number = 1
            text = "Stable content. " * 30

        kwargs = dict(
            tenant_id="tenant-1",
            document_id=7,
            claim_id=3,
            document_type="pdf",
            pages=[Page()],
            config=self._config(),
        )
        first = build_document_chunks(**kwargs)
        second = build_document_chunks(**kwargs)

        self.assertEqual(
            [chunk.chunk_id for chunk in first.chunks],
            [chunk.chunk_id for chunk in second.chunks],
        )
        self.assertTrue(all(len(chunk.chunk_id) == 64 for chunk in first.chunks))

    def test_chunk_ids_change_when_content_changes(self):
        class PageOne:
            page_number = 1
            text = "Original policy wording. " * 20

        class PageTwo:
            page_number = 1
            text = "Updated policy wording. " * 20

        kwargs = dict(
            tenant_id="tenant-1",
            document_id=7,
            claim_id=3,
            document_type="pdf",
            config=self._config(),
        )
        first = build_document_chunks(pages=[PageOne()], **kwargs)
        second = build_document_chunks(pages=[PageTwo()], **kwargs)

        self.assertNotEqual(first.chunks[0].chunk_id, second.chunks[0].chunk_id)

    def test_duplicate_text_is_deduplicated(self):
        class Page:
            def __init__(self, number, text):
                self.page_number = number
                self.text = text

        repeated = "Identical page content. " * 20
        result = build_document_chunks(
            tenant_id="tenant-1",
            document_id=7,
            claim_id=3,
            document_type="pdf",
            pages=[Page(1, repeated), Page(2, repeated)],
            config=self._config(),
        )

        self.assertGreater(result.duplicates_removed, 0)
        self.assertTrue(all(chunk.page_number == 1 for chunk in result.chunks))

    def test_chunk_metadata_fields(self):
        class Page:
            page_number = 4
            text = "Metadata aware chunking. " * 10

        result = build_document_chunks(
            tenant_id="tenant-1",
            document_id=7,
            claim_id=3,
            document_type="pdf",
            pages=[Page()],
            config=self._config(chunk_size=80),
        )
        chunk = result.chunks[0]

        self.assertEqual(chunk.page_number, 4)
        self.assertEqual(chunk.chunk_index, 0)
        self.assertEqual(chunk.char_count, len(chunk.text))
        self.assertEqual(len(chunk.content_hash), 64)
        self.assertEqual(
            chunk.as_metadata()["chunk_id"],
            chunk.chunk_id,
        )
