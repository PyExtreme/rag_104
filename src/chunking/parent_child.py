"""Parent-child chunking strategy for enterprise RAG.

The core idea: embed SMALL chunks for precision retrieval,
but return LARGE parent chunks for full-context generation.

This solves the fundamental chunk-size dilemma:
- Small chunks → better retrieval accuracy (less noise in embeddings)
- Large chunks → better generation quality (more context for the LLM)
"""

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """Represents a single chunk of text with metadata.

    Attributes:
        text: The chunk content.
        chunk_id: Unique identifier for this chunk.
        parent_id: ID of the parent chunk (None if this IS a parent).
        doc_id: Source document identifier.
        chunk_type: Either 'parent' or 'child'.
        metadata: Arbitrary metadata (author, date, tags, etc.).
        start_char: Starting character offset in the original document.
        end_char: Ending character offset in the original document.
    """

    text: str
    chunk_id: str = ""
    parent_id: Optional[str] = None
    doc_id: str = ""
    chunk_type: str = "child"  # 'parent' or 'child'
    metadata: dict = field(default_factory=dict)
    start_char: int = 0
    end_char: int = 0

    def __post_init__(self) -> None:
        if not self.chunk_id:
            self.chunk_id = self._generate_id()

    def _generate_id(self) -> str:
        """Generate a deterministic ID based on content and position."""
        content = f"{self.doc_id}:{self.start_char}:{self.end_char}:{self.text[:50]}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]


class ParentChildChunker:
    """Implements the parent-child chunking strategy.

    Splits documents into large parent chunks, then subdivides each
    parent into smaller child chunks. Child chunks are embedded for
    retrieval, but parent chunks are returned for LLM context.

    Args:
        parent_chunk_size: Target size for parent chunks (in characters).
        child_chunk_size: Target size for child chunks (in characters).
        child_overlap: Overlap between consecutive child chunks.
    """

    def __init__(
        self,
        parent_chunk_size: int = 1500,
        child_chunk_size: int = 300,
        child_overlap: int = 50,
    ) -> None:
        if child_chunk_size >= parent_chunk_size:
            raise ValueError(
                f"child_chunk_size ({child_chunk_size}) must be < "
                f"parent_chunk_size ({parent_chunk_size})"
            )
        self.parent_chunk_size = parent_chunk_size
        self.child_chunk_size = child_chunk_size
        self.child_overlap = child_overlap
        logger.info(
            "ParentChildChunker initialized: parent=%d, child=%d, overlap=%d",
            parent_chunk_size,
            child_chunk_size,
            child_overlap,
        )

    def chunk_document(
        self,
        text: str,
        doc_id: str = "doc_0",
        metadata: Optional[dict] = None,
    ) -> tuple[list[Chunk], list[Chunk]]:
        """Split a document into parent and child chunks.

        Args:
            text: The full document text.
            doc_id: Unique document identifier.
            metadata: Document-level metadata to propagate to all chunks.

        Returns:
            A tuple of (parent_chunks, child_chunks).
        """
        metadata = metadata or {}
        parent_chunks = self._create_parent_chunks(text, doc_id, metadata)
        child_chunks = []

        for parent in parent_chunks:
            children = self._create_child_chunks(parent)
            child_chunks.extend(children)

        logger.info(
            "Document '%s': %d parents → %d children",
            doc_id,
            len(parent_chunks),
            len(child_chunks),
        )
        return parent_chunks, child_chunks

    def _create_parent_chunks(
        self, text: str, doc_id: str, metadata: dict
    ) -> list[Chunk]:
        """Split text into parent-sized chunks at sentence boundaries."""
        chunks: list[Chunk] = []
        sentences = self._split_into_sentences(text)

        current_text = ""
        current_start = 0
        char_pos = 0

        for sentence in sentences:
            if (
                len(current_text) + len(sentence) > self.parent_chunk_size
                and current_text
            ):
                chunk = Chunk(
                    text=current_text.strip(),
                    doc_id=doc_id,
                    chunk_type="parent",
                    metadata=metadata.copy(),
                    start_char=current_start,
                    end_char=char_pos,
                )
                chunks.append(chunk)
                current_text = ""
                current_start = char_pos

            current_text += sentence
            char_pos += len(sentence)

        # Don't forget the last chunk
        if current_text.strip():
            chunk = Chunk(
                text=current_text.strip(),
                doc_id=doc_id,
                chunk_type="parent",
                metadata=metadata.copy(),
                start_char=current_start,
                end_char=char_pos,
            )
            chunks.append(chunk)

        return chunks

    def _create_child_chunks(self, parent: Chunk) -> list[Chunk]:
        """Subdivide a parent chunk into overlapping child chunks."""
        children: list[Chunk] = []
        text = parent.text
        step = self.child_chunk_size - self.child_overlap
        start = 0

        while start < len(text):
            end = min(start + self.child_chunk_size, len(text))
            child_text = text[start:end].strip()

            if child_text:
                child = Chunk(
                    text=child_text,
                    doc_id=parent.doc_id,
                    parent_id=parent.chunk_id,
                    chunk_type="child",
                    metadata=parent.metadata.copy(),
                    start_char=parent.start_char + start,
                    end_char=parent.start_char + end,
                )
                children.append(child)

            if end >= len(text):
                break
            start += step

        return children

    @staticmethod
    def _split_into_sentences(text: str) -> list[str]:
        """Naive sentence splitting — keeps delimiters attached.

        For production, consider using spaCy or nltk.sent_tokenize.
        """
        import re

        # Split on sentence-ending punctuation, keeping the delimiter
        parts = re.split(r"(?<=[.!?])\s+", text)
        return [p + " " for p in parts if p.strip()]

    def get_parent_for_child(
        self, child: Chunk, parent_store: dict[str, Chunk]
    ) -> Optional[Chunk]:
        """Look up the parent chunk for a given child.

        Args:
            child: The child chunk.
            parent_store: A dict mapping parent_id → parent Chunk.

        Returns:
            The parent Chunk, or None if not found.
        """
        if child.parent_id and child.parent_id in parent_store:
            return parent_store[child.parent_id]
        logger.warning("Parent not found for child %s", child.chunk_id)
        return None
