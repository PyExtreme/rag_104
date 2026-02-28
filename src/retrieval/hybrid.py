"""Hybrid retrieval — combining BM25 (lexical) and vector (semantic) search.

Neither BM25 nor vector search alone is sufficient:
- BM25 excels at exact keyword matching but misses semantic similarity
- Vector search captures meaning but can miss exact terms/names

Hybrid search combines both using Reciprocal Rank Fusion (RRF).
"""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """A single retrieval result with its scores.

    Attributes:
        chunk_id: Identifier of the retrieved chunk.
        text: The chunk text content.
        vector_score: Cosine similarity score from vector search.
        bm25_score: BM25 relevance score.
        rrf_score: Combined Reciprocal Rank Fusion score.
        metadata: Chunk metadata.
    """

    chunk_id: str
    text: str
    vector_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    metadata: dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class HybridRetriever:
    """Combines BM25 and vector search using Reciprocal Rank Fusion.

    Args:
        embedding_model_name: Name of the sentence-transformer model.
        bm25_weight: Weight for BM25 scores in fusion (0-1).
        vector_weight: Weight for vector scores in fusion (0-1).
        rrf_k: RRF constant (default 60, as per original paper).
    """

    def __init__(
        self,
        embedding_model_name: str = "all-MiniLM-L6-v2",
        bm25_weight: float = 0.3,
        vector_weight: float = 0.7,
        rrf_k: int = 60,
    ) -> None:
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        self.rrf_k = rrf_k

        # These are populated when documents are indexed
        self.bm25_index: Optional[BM25Okapi] = None
        self.corpus_texts: list[str] = []
        self.corpus_ids: list[str] = []
        self.corpus_metadata: list[dict] = []
        self.corpus_embeddings: Optional[np.ndarray] = None

        logger.info(
            "HybridRetriever initialized: bm25_w=%.2f, vector_w=%.2f",
            bm25_weight,
            vector_weight,
        )

    def index_documents(
        self,
        texts: list[str],
        ids: list[str],
        metadatas: Optional[list[dict]] = None,
    ) -> None:
        """Build both BM25 and vector indices from documents.

        Args:
            texts: List of document/chunk texts.
            ids: Corresponding chunk IDs.
            metadatas: Optional list of metadata dicts.
        """
        self.corpus_texts = texts
        self.corpus_ids = ids
        self.corpus_metadata = metadatas or [{} for _ in texts]

        # Build BM25 index
        tokenized = [text.lower().split() for text in texts]
        self.bm25_index = BM25Okapi(tokenized)

        # Build vector index
        self.corpus_embeddings = self.embedding_model.encode(
            texts, show_progress_bar=True, normalize_embeddings=True
        )

        logger.info("Indexed %d documents for hybrid retrieval", len(texts))

    def search(
        self,
        query: str,
        top_k: int = 10,
        metadata_filter: Optional[dict] = None,
    ) -> list[RetrievalResult]:
        """Perform hybrid search combining BM25 and vector similarity.

        Args:
            query: The search query.
            top_k: Number of results to return.
            metadata_filter: Optional metadata constraints.

        Returns:
            List of RetrievalResult sorted by RRF score.
        """
        if not self.corpus_texts:
            logger.warning("No documents indexed. Call index_documents() first.")
            return []

        # Get BM25 scores
        bm25_scores = self._bm25_search(query)

        # Get vector scores
        vector_scores = self._vector_search(query)

        # Apply metadata filtering (pre-fusion)
        valid_indices = self._apply_metadata_filter(metadata_filter)

        # Fuse with RRF
        results = self._reciprocal_rank_fusion(
            bm25_scores, vector_scores, valid_indices
        )

        return results[:top_k]

    def _bm25_search(self, query: str) -> np.ndarray:
        """Get BM25 scores for all documents."""
        tokenized_query = query.lower().split()
        return self.bm25_index.get_scores(tokenized_query)

    def _vector_search(self, query: str) -> np.ndarray:
        """Get cosine similarity scores for all documents."""
        query_embedding = self.embedding_model.encode(
            [query], normalize_embeddings=True
        )
        return np.dot(self.corpus_embeddings, query_embedding.T).flatten()

    def _apply_metadata_filter(
        self, metadata_filter: Optional[dict]
    ) -> set[int]:
        """Return indices of documents matching the metadata filter."""
        if not metadata_filter:
            return set(range(len(self.corpus_texts)))

        valid = set()
        for i, meta in enumerate(self.corpus_metadata):
            if all(meta.get(k) == v for k, v in metadata_filter.items()):
                valid.add(i)

        logger.debug("Metadata filter kept %d/%d docs", len(valid), len(self.corpus_texts))
        return valid

    def _reciprocal_rank_fusion(
        self,
        bm25_scores: np.ndarray,
        vector_scores: np.ndarray,
        valid_indices: set[int],
    ) -> list[RetrievalResult]:
        """Combine BM25 and vector rankings using RRF.

        RRF score for document d = Σ 1/(k + rank(d)) across all rankers.
        This is robust because it depends on ranks, not raw scores.
        """
        # Get rankings (argsort descending)
        bm25_ranks = np.argsort(-bm25_scores)
        vector_ranks = np.argsort(-vector_scores)

        # Build rank lookup: doc_index → rank_position
        bm25_rank_map = {doc_idx: rank for rank, doc_idx in enumerate(bm25_ranks)}
        vector_rank_map = {doc_idx: rank for rank, doc_idx in enumerate(vector_ranks)}

        results = []
        for idx in valid_indices:
            bm25_rrf = 1.0 / (self.rrf_k + bm25_rank_map[idx])
            vector_rrf = 1.0 / (self.rrf_k + vector_rank_map[idx])

            combined_rrf = (
                self.bm25_weight * bm25_rrf + self.vector_weight * vector_rrf
            )

            results.append(
                RetrievalResult(
                    chunk_id=self.corpus_ids[idx],
                    text=self.corpus_texts[idx],
                    vector_score=float(vector_scores[idx]),
                    bm25_score=float(bm25_scores[idx]),
                    rrf_score=combined_rrf,
                    metadata=self.corpus_metadata[idx],
                )
            )

        results.sort(key=lambda r: r.rrf_score, reverse=True)
        return results
