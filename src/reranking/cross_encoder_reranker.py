"""Cross-encoder reranking for precision retrieval.

Why reranking matters:
- Bi-encoders (embedding models) encode query and document INDEPENDENTLY
- Cross-encoders process query + document TOGETHER via full attention
- This gives much higher accuracy but is too slow for first-stage retrieval
- Solution: use bi-encoder for recall (top-100), cross-encoder for precision (top-5)
"""

import logging
from dataclasses import dataclass

from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)


@dataclass
class RerankResult:
    """A reranked retrieval result.

    Attributes:
        chunk_id: Identifier of the chunk.
        text: The chunk text.
        original_score: Score from the initial retrieval stage.
        rerank_score: Score from the cross-encoder.
        metadata: Chunk metadata.
    """

    chunk_id: str
    text: str
    original_score: float
    rerank_score: float
    metadata: dict


class CrossEncoderReranker:
    """Reranks retrieved documents using a cross-encoder model.

    The cross-encoder takes (query, document) pairs and produces a
    relevance score using full bidirectional attention — much more
    accurate than bi-encoder similarity but O(n) per query-doc pair.

    Args:
        model_name: The cross-encoder model to use.
        top_k: Number of top results to return after reranking.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_k: int = 5,
    ) -> None:
        self.model = CrossEncoder(model_name)
        self.top_k = top_k
        logger.info("CrossEncoderReranker initialized with model=%s", model_name)

    def rerank(
        self,
        query: str,
        documents: list[dict],
        top_k: int | None = None,
    ) -> list[RerankResult]:
        """Rerank documents by cross-encoder relevance to the query.

        Args:
            query: The user query.
            documents: List of dicts with 'chunk_id', 'text', 'score', 'metadata'.
            top_k: Override for number of results to return.

        Returns:
            List of RerankResult sorted by cross-encoder score (descending).
        """
        k = top_k or self.top_k

        if not documents:
            return []

        # Prepare (query, document) pairs for the cross-encoder
        pairs = [(query, doc["text"]) for doc in documents]

        # Score all pairs
        scores = self.model.predict(pairs)

        # Build results
        results = []
        for doc, score in zip(documents, scores):
            results.append(
                RerankResult(
                    chunk_id=doc["chunk_id"],
                    text=doc["text"],
                    original_score=doc.get("score", 0.0),
                    rerank_score=float(score),
                    metadata=doc.get("metadata", {}),
                )
            )

        # Sort by rerank score
        results.sort(key=lambda r: r.rerank_score, reverse=True)

        logger.info(
            "Reranked %d docs → top %d (best=%.3f, worst=%.3f)",
            len(results),
            k,
            results[0].rerank_score if results else 0,
            results[min(k, len(results)) - 1].rerank_score if results else 0,
        )

        return results[:k]
