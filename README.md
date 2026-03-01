---
title: Enterprise RAG System
emoji: 🏗️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: "5.0.0"
app_file: app.py
pinned: false
---

# Designing an Enterprise-Grade RAG System

A production-grade Retrieval-Augmented Generation system built from scratch — no LangChain, no shortcuts.

## 🎯 What This Project Covers

| Module | Concept | Status |
|--------|---------|--------|
| 1 | Parent-Child Chunking | 🔲 |
| 2 | Multi-Query Retrieval | 🔲 |
| 3 | Hybrid Search (BM25 + Vectors) | 🔲 |
| 4 | Reranking (Cross-Encoder) | 🔲 |
| 5 | Metadata Filtering | 🔲 |
| 6 | Grounding & Citation | 🔲 |
| 7 | Evaluation Framework | 🔲 |
| 8 | Production Hardening | 🔲 |

## 🏗️ Architecture

```
Documents → Ingestion → Parent-Child Chunking → Metadata Extraction
                                ↓
                    ChromaDB (vectors + metadata)
                    BM25 Index (lexical)
                                ↓
Query → Multi-Query Expansion → Hybrid Retrieval → Reranking → LLM Generation
                                                        ↓
                                            Grounded Response + Citations
```

## 🛠️ Tech Stack

- **LLM**: Ollama (local, any model — llama3, mistral, etc.)
- **Embeddings**: sentence-transformers (all-MiniLM-L6-v2)
- **Vector Store**: ChromaDB
- **Lexical Search**: rank-bm25
- **Reranking**: cross-encoder/ms-marco-MiniLM-L-6-v2
- **Document Parsing**: PyMuPDF, python-docx
- **Language**: Python 3.13

## 🚀 Quick Start

```bash
# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Make sure Ollama is running
ollama serve

# Pull a model (if not already done)
ollama pull llama3.2

# Launch the notebook
jupyter notebook notebooks/enterprise_rag_masterclass.ipynb
```

## 📁 Project Structure

```
rag_104/
├── src/
│   ├── chunking/        # Parent-child & recursive chunking
│   ├── retrieval/       # Multi-query, hybrid search
│   ├── reranking/       # Cross-encoder reranking
│   ├── indexing/        # Document ingestion & vector store
│   ├── evaluation/      # Faithfulness & relevance metrics
│   ├── grounding/       # Citation & hallucination control
│   ├── llm/             # Ollama client wrapper
│   └── pipeline.py      # End-to-end orchestrator
├── notebooks/
│   └── enterprise_rag_masterclass.ipynb
├── data/sample/         # Sample documents for testing
├── configs/             # YAML configuration
├── tests/               # Test suite
└── requirements.txt
```

## 📖 Learning Notebook

The `notebooks/enterprise_rag_masterclass.ipynb` notebook walks through every concept with:
- Intuitive explanations
- Mathematical/algorithmic foundations
- Failure mode analysis
- Production trade-offs
- Working code examples
- Deep conceptual questions

## License

Internal use only.
