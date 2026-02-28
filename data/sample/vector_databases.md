# Vector Databases and Similarity Search

## Overview

Vector databases are specialized storage systems designed to efficiently index, store, and query high-dimensional vector embeddings. They are a critical component in modern AI applications, particularly in Retrieval-Augmented Generation (RAG) systems, recommendation engines, and semantic search.

## Why Vector Databases?

Traditional databases excel at exact-match queries (SQL WHERE clauses) but cannot natively handle "find me things similar to X" queries. Vector databases solve this by supporting approximate nearest neighbor (ANN) search over embedding spaces.

When a document or query is encoded by an embedding model like all-MiniLM-L6-v2 or text-embedding-ada-002, it becomes a dense vector (e.g., 384 or 1536 dimensions). Finding the most similar vectors requires computing distances across potentially millions of vectors efficiently.

## Distance Metrics

The most common distance metrics for vector similarity are:

1. **Cosine Similarity**: Measures the cosine of the angle between two vectors. Ranges from -1 to 1 (or 0 to 1 for normalized vectors). Widely used for text embeddings.

2. **Euclidean Distance (L2)**: Measures straight-line distance between points. Useful when magnitude matters.

3. **Dot Product**: Equivalent to cosine similarity for normalized vectors. Faster to compute.

## Indexing Algorithms

### HNSW (Hierarchical Navigable Small World)
The most popular ANN algorithm. Builds a multi-layer graph where each layer is a navigable small-world network. Provides excellent recall (>95%) with sub-millisecond query times. Trade-off: high memory usage.

### IVF (Inverted File Index)
Partitions the vector space into clusters using k-means. At query time, only the nearest clusters are searched. Good balance of speed and memory.

### PQ (Product Quantization)
Compresses vectors by splitting them into sub-vectors and quantizing each independently. Dramatically reduces memory but at a cost to accuracy.

## ChromaDB

ChromaDB is an open-source embedding database designed for AI applications. Key features:
- Simple Python API
- In-memory and persistent storage modes
- Built-in support for metadata filtering
- Automatic embedding generation via integration with embedding models
- HNSW-based indexing for fast similarity search

## Metadata Filtering in Vector Databases

One critical feature for enterprise RAG is the ability to combine vector similarity with metadata constraints. For example:
- "Find documents similar to this query BUT only from 2024"
- "Find relevant technical docs BUT only in the 'engineering' category"

This is called "filtered search" or "hybrid metadata search." ChromaDB supports this via its where clause:

```python
results = collection.query(
    query_embeddings=[embedding],
    where={"category": "engineering", "year": {"$gte": 2024}},
    n_results=10
)
```

## Performance Considerations

For production RAG systems:
- **Index build time**: HNSW can take minutes for millions of vectors
- **Query latency**: Sub-millisecond for HNSW, 1-10ms for IVF
- **Memory**: HNSW requires ~1.5x the raw vector size
- **Accuracy**: ANN is approximate — expect 95-99% recall vs exact search
- **Scalability**: Single-node ChromaDB handles ~1M vectors comfortably

## The Embedding Quality Problem

The quality of your vector search is bounded by the quality of your embeddings. A poor embedding model will produce a poor vector database, regardless of the indexing algorithm. This is why the choice of embedding model is one of the most important decisions in a RAG system.

Common embedding models for RAG:
- **all-MiniLM-L6-v2**: Fast, 384 dimensions, good for general use
- **BGE-base-en-v1.5**: Better quality, 768 dimensions
- **GTE-large**: High quality, 1024 dimensions, slower
- **Instructor-XL**: Best quality for specialized domains
