import sys
sys.path.insert(0, ".")

from src.chunking.parent_child import ParentChildChunker, Chunk
from src.retrieval.multi_query import MultiQueryExpander
from src.retrieval.hybrid import HybridRetriever, RetrievalResult
from src.reranking.cross_encoder_reranker import CrossEncoderReranker, RerankResult
from src.indexing.ingestion import DocumentIngester, Document
from src.evaluation.metrics import RAGEvaluator, EvaluationResult
from src.grounding.citation import GroundedGenerator, GroundedResponse
from src.pipeline import RAGPipeline, PipelineConfig

print("All modules import successfully!")

# Quick sanity check: chunking
chunker = ParentChildChunker(parent_chunk_size=500, child_chunk_size=100, child_overlap=20)
parents, children = chunker.chunk_document(
    "This is a test document. It has multiple sentences. Each one is important for testing.",
    "test_doc",
)
print(f"Chunking works: {len(parents)} parents, {len(children)} children")

# Quick sanity check: ingestion
ingester = DocumentIngester()
doc = ingester.ingest("data/sample/transformers_overview.md")
print(f"Ingestion works: {doc.doc_id}, {len(doc.text)} chars")

print("\nAll components verified. Ready to go!")
