"""Enterprise-Grade RAG System — Gradio Web Interface.

This is the main entry-point for the deployed application.
HuggingFace Spaces looks for `app.py` at the repo root.
"""

import json
import logging
import os
import time
from pathlib import Path
from typing import Optional

import gradio as gr

from src.chunking.parent_child import ParentChildChunker
from src.grounding.citation import GroundedGenerator
from src.indexing.ingestion import DocumentIngester
from src.llm import create_llm_client
from src.reranking.cross_encoder_reranker import CrossEncoderReranker
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.multi_query import MultiQueryExpander

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("rag_app")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = PROJECT_ROOT / "uploads"
SAMPLE_DIR = PROJECT_ROOT / "data" / "sample"
UPLOAD_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Global state  (initialised lazily on first use)
# ---------------------------------------------------------------------------
_pipeline: Optional[dict] = None  # holds all components


def _get_pipeline() -> dict:
    """Lazy-initialise the full RAG pipeline (heavy model loads)."""
    global _pipeline
    if _pipeline is not None:
        return _pipeline

    logger.info("🔧 Initialising pipeline components …")
    t0 = time.time()

    llm = create_llm_client()
    llm_ok = llm.is_available()
    logger.info("LLM backend available: %s", llm_ok)

    chunker = ParentChildChunker(
        parent_chunk_size=1500,
        child_chunk_size=300,
        child_overlap=50,
    )

    retriever = HybridRetriever(
        embedding_model_name="all-MiniLM-L6-v2",
        bm25_weight=0.3,
        vector_weight=0.7,
    )

    reranker = CrossEncoderReranker(
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_k=5,
    )

    expander = MultiQueryExpander(llm_client=llm, num_expansions=3)
    generator = GroundedGenerator(llm_client=llm)
    ingester = DocumentIngester()

    _pipeline = dict(
        llm=llm,
        llm_ok=llm_ok,
        chunker=chunker,
        retriever=retriever,
        reranker=reranker,
        expander=expander,
        generator=generator,
        ingester=ingester,
        parent_store={},
        doc_registry=[],  # list of ingested file names
        indexed=False,
    )

    # Auto-load sample docs + any previously-uploaded docs
    _ingest_directory(SAMPLE_DIR)
    _ingest_directory(UPLOAD_DIR)

    elapsed = time.time() - t0
    logger.info("✅ Pipeline ready in %.1fs", elapsed)
    return _pipeline


# ---------------------------------------------------------------------------
# Document handling helpers
# ---------------------------------------------------------------------------

SUPPORTED_EXT = {".pdf", ".md", ".txt", ".json"}


def _ingest_directory(directory: Path) -> None:
    """Ingest every supported file in *directory*."""
    pipe = _pipeline  # called after _pipeline is set
    if pipe is None or not directory.exists():
        return
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() in SUPPORTED_EXT and path.name not in pipe["doc_registry"]:
            _ingest_single(path)


def _ingest_single(path: Path) -> None:
    """Ingest one document into the pipeline."""
    pipe = _pipeline
    try:
        doc = pipe["ingester"].ingest(str(path))
        parents, children = pipe["chunker"].chunk_document(
            doc.text, doc.doc_id, doc.metadata,
        )
        for p in parents:
            pipe["parent_store"][p.chunk_id] = p

        texts = [c.text for c in children]
        ids = [c.chunk_id for c in children]
        metas = [{**c.metadata, "parent_id": c.parent_id, "doc_id": c.doc_id} for c in children]

        # HybridRetriever re-indexes the full corpus each time — fine at
        # portfolio scale.  For production you'd use incremental indexing.
        existing_texts = pipe["retriever"].corpus_texts
        existing_ids = pipe["retriever"].corpus_ids
        existing_meta = pipe["retriever"].corpus_metadata

        pipe["retriever"].index_documents(
            existing_texts + texts,
            existing_ids + ids,
            existing_meta + metas,
        )
        pipe["doc_registry"].append(path.name)
        pipe["indexed"] = True
        logger.info("Ingested %s (%d children)", path.name, len(children))
    except Exception as e:
        logger.error("Failed to ingest %s: %s", path.name, e)


# ---------------------------------------------------------------------------
# Core query function
# ---------------------------------------------------------------------------

def answer_query(
    question: str,
    use_multi_query: bool,
    use_reranking: bool,
    history: list,
) -> tuple:
    """Run the full RAG pipeline and return results for the UI."""
    pipe = _get_pipeline()

    if not pipe["indexed"]:
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": "⚠️ No documents indexed yet. Please upload a document first."})
        return history, "", ""

    if not pipe["llm_ok"]:
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": "⚠️ LLM backend not available. Check your GROQ_API_KEY or Ollama server."})
        return history, "", ""

    t0 = time.time()

    # 1) Query expansion
    if use_multi_query:
        queries = pipe["expander"].expand(question)
    else:
        queries = [question]

    # 2) Hybrid retrieval (all expanded queries)
    all_results = {}
    for q in queries:
        for r in pipe["retriever"].search(q, top_k=15):
            if r.chunk_id not in all_results or r.rrf_score > all_results[r.chunk_id].rrf_score:
                all_results[r.chunk_id] = r

    retrieved = sorted(all_results.values(), key=lambda r: r.rrf_score, reverse=True)

    # 3) Reranking
    if use_reranking and retrieved:
        rerank_input = [
            {"chunk_id": r.chunk_id, "text": r.text, "score": r.rrf_score, "metadata": r.metadata}
            for r in retrieved
        ]
        reranked = pipe["reranker"].rerank(question, rerank_input)
        final_docs = []
        for rr in reranked:
            pid = rr.metadata.get("parent_id")
            if pid and pid in pipe["parent_store"]:
                p = pipe["parent_store"][pid]
                final_docs.append({"text": p.text, "chunk_id": p.chunk_id, "metadata": p.metadata})
            else:
                final_docs.append({"text": rr.text, "chunk_id": rr.chunk_id, "metadata": rr.metadata})
    else:
        final_docs = [{"text": r.text, "chunk_id": r.chunk_id, "metadata": r.metadata} for r in retrieved[:5]]

    # 4) Grounded generation
    response = pipe["generator"].generate(question, final_docs)

    elapsed = time.time() - t0

    # Build retrieval details panel
    details_lines = [f"**⏱ Latency:** {elapsed:.2f}s  •  **Queries:** {len(queries)}  •  **Retrieved:** {len(retrieved)}  •  **Final docs:** {len(final_docs)}\n"]
    if len(queries) > 1:
        details_lines.append("**Expanded queries:**")
        for i, q in enumerate(queries):
            details_lines.append(f"  {i+1}. {q}")
        details_lines.append("")

    details_lines.append("**Sources used:**")
    for i, (cid, ctext) in enumerate(response.citations, 1):
        details_lines.append(f"  [{i}] `{cid[:12]}…` — _{ctext[:80]}…_")

    details_md = "\n".join(details_lines)

    # Build pipeline trace
    trace = (
        f"Multi-query: {'✅' if use_multi_query else '⬜'}  |  "
        f"Hybrid search: ✅  |  "
        f"Reranking: {'✅' if use_reranking else '⬜'}  |  "
        f"Grounded: {'✅' if response.is_grounded else '⚠️'}  |  "
        f"Citations: {len(response.citations)}"
    )

    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": response.answer})
    return history, details_md, trace


# ---------------------------------------------------------------------------
# File upload handler
# ---------------------------------------------------------------------------

def handle_upload(files) -> str:
    """Save uploaded files and ingest them."""
    if files is None:
        return "No files uploaded."

    pipe = _get_pipeline()
    results = []
    for f in files:
        src = Path(f.name if hasattr(f, "name") else f)
        dest = UPLOAD_DIR / src.name
        # Gradio gives us a temp path; copy to upload dir
        if src != dest:
            import shutil
            shutil.copy2(str(src), str(dest))
        _ingest_single(dest)
        results.append(f"✅ {src.name}")

    return "\n".join(results) if results else "No supported files found."


def get_doc_list() -> str:
    """Return a markdown list of indexed documents."""
    pipe = _get_pipeline()
    if not pipe["doc_registry"]:
        return "_No documents indexed yet._"
    lines = [f"- 📄 {name}" for name in pipe["doc_registry"]]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

DESCRIPTION = """\
# 🏗️ Enterprise-Grade RAG System

**Advanced Retrieval-Augmented Generation — built from scratch, no LangChain.**

| Component | Implementation |
|-----------|---------------|
| Chunking | Parent-child (small embeds → large context) |
| Retrieval | Hybrid: BM25 + vector with Reciprocal Rank Fusion |
| Reranking | Cross-encoder (ms-marco-MiniLM) |
| Generation | Grounded with inline citations |
| Evaluation | Faithfulness & relevance scoring |

Upload your own documents or query the pre-loaded samples. Every answer is grounded in retrieved evidence with traceable citations.
"""


def build_ui() -> gr.Blocks:
    """Construct the Gradio Blocks interface."""

    with gr.Blocks(title="Enterprise RAG") as demo:
        gr.Markdown(DESCRIPTION)

        with gr.Row():
            # ---- LEFT: Document management ----
            with gr.Column(scale=1):
                gr.Markdown("### 📁 Documents")
                doc_list = gr.Markdown(value="_Loading…_")
                upload = gr.File(
                    label="Upload documents",
                    file_count="multiple",
                    file_types=[".pdf", ".md", ".txt", ".json"],
                )
                upload_status = gr.Textbox(label="Upload status", interactive=False)
                refresh_btn = gr.Button("🔄 Refresh document list", size="sm")

                gr.Markdown("### ⚙️ Pipeline Options")
                use_mq = gr.Checkbox(value=True, label="Multi-query expansion")
                use_rr = gr.Checkbox(value=True, label="Cross-encoder reranking")

            # ---- RIGHT: Chat ----
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    label="RAG Chat",
                    height=420,
                )
                with gr.Row():
                    msg = gr.Textbox(
                        placeholder="Ask a question about your documents…",
                        show_label=False,
                        scale=5,
                        container=False,
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1)

                trace = gr.Textbox(label="Pipeline trace", interactive=False)
                details = gr.Markdown(label="Retrieval details")

        # ---- Event wiring ----
        send_btn.click(
            answer_query,
            inputs=[msg, use_mq, use_rr, chatbot],
            outputs=[chatbot, details, trace],
        ).then(lambda: "", outputs=msg)

        msg.submit(
            answer_query,
            inputs=[msg, use_mq, use_rr, chatbot],
            outputs=[chatbot, details, trace],
        ).then(lambda: "", outputs=msg)

        upload.upload(handle_upload, inputs=upload, outputs=upload_status).then(
            get_doc_list, outputs=doc_list
        )
        refresh_btn.click(get_doc_list, outputs=doc_list)
        demo.load(get_doc_list, outputs=doc_list)

    return demo


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Pre-warm pipeline so first query is fast
    _get_pipeline()

    demo = build_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        share=False,
        theme=gr.themes.Soft(primary_hue="blue", secondary_hue="slate"),
    )
