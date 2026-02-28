"""End-to-end RAG pipeline orchestrator.

Wires together all components:
Ingestion → Chunking → Indexing → Retrieval → Reranking → Generation → Evaluation
"""

import logging
from dataclasses import dataclass
from typing import Optional

import yaml

from src.chunking.parent_child import Chunk, ParentChildChunker
from src.grounding.citation import GroundedGenerator, GroundedResponse
from src.llm import create_llm_client
from src.reranking.cross_encoder_reranker import CrossEncoderReranker
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.multi_query import MultiQueryExpander

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Configuration for the RAG pipeline."""

    llm_backend: str = ""  # "ollama" or "groq" — auto-detected if empty
    llm_model: str = "llama3.2"
    llm_base_url: str = "http://localhost:11434"
    embedding_model: str = "all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    parent_chunk_size: int = 1500
    child_chunk_size: int = 300
    child_overlap: int = 50
    top_k_retrieval: int = 15
    top_k_rerank: int = 5
    num_query_expansions: int = 3
    bm25_weight: float = 0.3
    vector_weight: float = 0.7

    @classmethod
    def from_yaml(cls, path: str) -> "PipelineConfig":
        """Load configuration from a YAML file."""
        with open(path) as f:
            cfg = yaml.safe_load(f)

        return cls(
            llm_backend=cfg.get("llm", {}).get("backend", ""),
            llm_model=cfg.get("llm", {}).get("model", "llama3.2"),
            llm_base_url=cfg.get("llm", {}).get("base_url", "http://localhost:11434"),
            embedding_model=cfg.get("embedding", {}).get("model_name", "all-MiniLM-L6-v2"),
            reranker_model=cfg.get("reranking", {}).get("model_name", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
            parent_chunk_size=cfg.get("chunking", {}).get("parent_chunk_size", 1500),
            child_chunk_size=cfg.get("chunking", {}).get("child_chunk_size", 300),
            child_overlap=cfg.get("chunking", {}).get("child_overlap", 50),
            top_k_retrieval=cfg.get("retrieval", {}).get("top_k_hybrid", 15),
            top_k_rerank=cfg.get("reranking", {}).get("top_k", 5),
            num_query_expansions=cfg.get("retrieval", {}).get("num_query_expansions", 3),
            bm25_weight=cfg.get("retrieval", {}).get("bm25_weight", 0.3),
            vector_weight=cfg.get("retrieval", {}).get("vector_weight", 0.7),
        )


class RAGPipeline:
    """End-to-end RAG pipeline orchestrator.

    Connects all components: chunking, retrieval, reranking, and generation.

    Args:
        config: Pipeline configuration.
    """

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.config = config or PipelineConfig()

        # Initialize components — backend auto-detected if not set
        self.llm = create_llm_client(
            backend=self.config.llm_backend,
            model=self.config.llm_model,
        )
        self.chunker = ParentChildChunker(
            parent_chunk_size=self.config.parent_chunk_size,
            child_chunk_size=self.config.child_chunk_size,
            child_overlap=self.config.child_overlap,
        )
        self.retriever = HybridRetriever(
            embedding_model_name=self.config.embedding_model,
            bm25_weight=self.config.bm25_weight,
            vector_weight=self.config.vector_weight,
        )
        self.query_expander = MultiQueryExpander(
            llm_client=self.llm,
            num_expansions=self.config.num_query_expansions,
        )
        self.reranker = CrossEncoderReranker(
            model_name=self.config.reranker_model,
            top_k=self.config.top_k_rerank,
        )
        self.generator = GroundedGenerator(llm_client=self.llm)

        # State
        self.parent_store: dict[str, Chunk] = {}
        self.is_indexed = False

        logger.info("RAGPipeline initialized with model=%s", self.config.llm_model)

    def ingest_and_index(
        self, texts: list[str], doc_ids: list[str], metadatas: Optional[list[dict]] = None,
    ) -> None:
        """Ingest documents: chunk them and build search indices.

        Args:
            texts: List of full document texts.
            doc_ids: Corresponding document IDs.
            metadatas: Optional metadata for each document.
        """
        metadatas = metadatas or [{} for _ in texts]
        all_child_texts = []
        all_child_ids = []
        all_child_meta = []

        for text, doc_id, meta in zip(texts, doc_ids, metadatas):
            parents, children = self.chunker.chunk_document(text, doc_id, meta)

            # Store parents for later lookup
            for p in parents:
                self.parent_store[p.chunk_id] = p

            # Collect children for indexing
            for c in children:
                all_child_texts.append(c.text)
                all_child_ids.append(c.chunk_id)
                child_meta = c.metadata.copy()
                child_meta["parent_id"] = c.parent_id
                child_meta["doc_id"] = c.doc_id
                all_child_meta.append(child_meta)

        # Build search indices
        self.retriever.index_documents(all_child_texts, all_child_ids, all_child_meta)
        self.is_indexed = True
        logger.info(
            "Indexed %d documents → %d child chunks",
            len(texts),
            len(all_child_texts),
        )

    def query(
        self,
        question: str,
        use_multi_query: bool = True,
        use_reranking: bool = True,
        metadata_filter: Optional[dict] = None,
    ) -> GroundedResponse:
        """Run the full RAG pipeline on a query.

        Args:
            question: The user question.
            use_multi_query: Whether to expand the query.
            use_reranking: Whether to rerank retrieved results.
            metadata_filter: Optional metadata constraints.

        Returns:
            A GroundedResponse with the answer and citations.
        """
        if not self.is_indexed:
            raise RuntimeError("No documents indexed. Call ingest_and_index() first.")

        # Step 1: Query expansion
        if use_multi_query:
            queries = self.query_expander.expand(question)
        else:
            queries = [question]

        # Step 2: Hybrid retrieval (for each expanded query)
        all_results = {}
        for q in queries:
            results = self.retriever.search(
                q, top_k=self.config.top_k_retrieval, metadata_filter=metadata_filter
            )
            for r in results:
                if r.chunk_id not in all_results or r.rrf_score > all_results[r.chunk_id].rrf_score:
                    all_results[r.chunk_id] = r

        retrieved = list(all_results.values())
        retrieved.sort(key=lambda r: r.rrf_score, reverse=True)

        # Step 3: Reranking
        if use_reranking and retrieved:
            rerank_input = [
                {
                    "chunk_id": r.chunk_id,
                    "text": r.text,
                    "score": r.rrf_score,
                    "metadata": r.metadata,
                }
                for r in retrieved
            ]
            reranked = self.reranker.rerank(question, rerank_input)

            # Resolve parent chunks for reranked children
            final_docs = []
            for rr in reranked:
                parent_id = rr.metadata.get("parent_id")
                if parent_id and parent_id in self.parent_store:
                    parent = self.parent_store[parent_id]
                    final_docs.append({
                        "text": parent.text,
                        "chunk_id": parent.chunk_id,
                        "metadata": parent.metadata,
                    })
                else:
                    final_docs.append({
                        "text": rr.text,
                        "chunk_id": rr.chunk_id,
                        "metadata": rr.metadata,
                    })
        else:
            final_docs = [
                {"text": r.text, "chunk_id": r.chunk_id, "metadata": r.metadata}
                for r in retrieved[: self.config.top_k_rerank]
            ]

        # Step 4: Grounded generation with citations
        response = self.generator.generate(question, final_docs)

        logger.info(
            "Query complete: %d queries → %d retrieved → %d final docs → grounded=%s",
            len(queries),
            len(retrieved),
            len(final_docs),
            response.is_grounded,
        )

        return response
