"""Document ingestion — Parse PDF, Markdown, TXT, and JSON files.

Extracts text content + metadata from multiple document formats.
"""

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """A parsed document with its content and metadata.

    Attributes:
        doc_id: Unique document identifier.
        text: Full text content of the document.
        metadata: Structured metadata (author, date, tags, etc.).
        source_path: Original file path.
        format: File format (pdf, md, txt, json).
    """

    doc_id: str
    text: str
    metadata: dict = field(default_factory=dict)
    source_path: str = ""
    format: str = "txt"


class DocumentIngester:
    """Parses documents from various formats into a unified Document object.

    Supported formats: PDF, Markdown, TXT, structured JSON.
    """

    def ingest(self, file_path: str, metadata: Optional[dict] = None) -> Document:
        """Parse a file and return a Document object.

        Args:
            file_path: Path to the document file.
            metadata: Optional additional metadata to attach.

        Returns:
            A Document with extracted text and metadata.

        Raises:
            ValueError: If the file format is unsupported.
            FileNotFoundError: If the file doesn't exist.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {file_path}")

        suffix = path.suffix.lower()
        base_metadata = metadata or {}
        base_metadata["filename"] = path.name
        base_metadata["ingested_at"] = datetime.now().isoformat()

        if suffix == ".pdf":
            text = self._parse_pdf(path)
            fmt = "pdf"
        elif suffix == ".md":
            text = self._parse_text(path)
            fmt = "md"
        elif suffix == ".txt":
            text = self._parse_text(path)
            fmt = "txt"
        elif suffix == ".json":
            text, json_meta = self._parse_json(path)
            base_metadata.update(json_meta)
            fmt = "json"
        else:
            raise ValueError(f"Unsupported format: {suffix}")

        doc = Document(
            doc_id=f"{path.stem}_{hash(file_path) % 10000:04d}",
            text=text,
            metadata=base_metadata,
            source_path=str(path),
            format=fmt,
        )
        logger.info("Ingested %s (%s): %d chars", path.name, fmt, len(text))
        return doc

    @staticmethod
    def _parse_pdf(path: Path) -> str:
        """Extract text from a PDF using PyMuPDF."""
        import pymupdf

        text_parts = []
        with pymupdf.open(str(path)) as doc:
            for page in doc:
                text_parts.append(page.get_text())
        return "\n".join(text_parts)

    @staticmethod
    def _parse_text(path: Path) -> str:
        """Read plain text or markdown files."""
        return path.read_text(encoding="utf-8")

    @staticmethod
    def _parse_json(path: Path) -> tuple[str, dict]:
        """Parse structured JSON — expects 'content' field + metadata fields."""
        data = json.loads(path.read_text(encoding="utf-8"))
        text = data.get("content", data.get("text", json.dumps(data)))
        meta = {k: v for k, v in data.items() if k not in ("content", "text")}
        return text, meta
