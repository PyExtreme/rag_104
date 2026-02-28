# Enterprise-Grade RAG System — Copilot Instructions

## Project Overview
This is an enterprise-grade Retrieval-Augmented Generation (RAG) system built from scratch using Ollama (local LLM), local embeddings, and ChromaDB. The project is designed as a learning + production-ready codebase.

## Architecture Principles
- **Modular design**: Each component (chunking, retrieval, reranking, evaluation) is a separate module
- **No heavy frameworks**: No LangChain — raw implementations for deep understanding
- **Local-first**: All LLM and embedding inference via Ollama / sentence-transformers
- **Production mindset**: Logging, error handling, config-driven behavior

## Tech Stack
- Python 3.13+
- Ollama (LLM inference)
- sentence-transformers (local embeddings + cross-encoder reranking)
- ChromaDB (vector store)
- rank-bm25 (lexical search)
- PyMuPDF (PDF parsing)

## Code Style
- Type hints on all functions
- Docstrings (Google style) on all public methods
- Logging via Python `logging` module (no print statements in src/)
- Config via YAML files or environment variables
- Tests in `tests/` using pytest patterns

## Module Map
- `src/chunking/` — Parent-child and recursive chunking strategies
- `src/retrieval/` — Multi-query expansion, hybrid search (BM25 + vector)
- `src/reranking/` — Cross-encoder and LLM-based reranking
- `src/indexing/` — Document ingestion, metadata extraction, vector store ops
- `src/evaluation/` — Faithfulness, relevance, and retrieval quality metrics
- `src/grounding/` — Citation generation, hallucination control
- `src/llm/` — Ollama client wrapper
- `src/pipeline.py` — End-to-end RAG pipeline orchestrator
