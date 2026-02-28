"""Citation generation and hallucination control.

Ensures that LLM responses are grounded in retrieved evidence,
with inline citations pointing back to source documents.
"""

import logging
from dataclasses import dataclass

from src.llm.base import BaseLLMClient

logger = logging.getLogger(__name__)

GROUNDED_GENERATION_PROMPT = """You are a precise, factual assistant.
Answer the question using ONLY the provided context. Follow these rules strictly:

1. Every factual claim MUST be supported by the context
2. Cite sources using [Source N] format after each claim
3. If the context doesn't contain enough information, say: "Insufficient evidence to answer this question."
4. Do NOT add information beyond what's in the context
5. If sources conflict, mention both perspectives with their citations

CONTEXT:
{context}

QUESTION: {query}

ANSWER (with citations):"""


@dataclass
class GroundedResponse:
    """A response with grounding metadata.

    Attributes:
        answer: The generated answer with inline citations.
        citations: List of (source_id, source_text) used.
        is_grounded: Whether the response was successfully grounded.
        confidence: Confidence that the answer is faithful (0-1).
    """

    answer: str
    citations: list[tuple[str, str]]
    is_grounded: bool
    confidence: float


class GroundedGenerator:
    """Generates grounded, cited responses from retrieved context.

    Args:
        llm_client: The Ollama LLM client.
        insufficient_threshold: Min number of relevant docs to attempt answering.
    """

    def __init__(
        self,
        llm_client: BaseLLMClient,
        insufficient_threshold: int = 1,
    ) -> None:
        self.llm = llm_client
        self.insufficient_threshold = insufficient_threshold
        logger.info("GroundedGenerator initialized")

    def generate(
        self,
        query: str,
        retrieved_docs: list[dict],
    ) -> GroundedResponse:
        """Generate a grounded response with citations.

        Args:
            query: The user question.
            retrieved_docs: List of dicts with 'text', 'chunk_id', 'metadata'.

        Returns:
            GroundedResponse with answer, citations, and grounding status.
        """
        if len(retrieved_docs) < self.insufficient_threshold:
            return GroundedResponse(
                answer="Insufficient evidence to answer this question. "
                "The retrieval system did not find enough relevant documents.",
                citations=[],
                is_grounded=False,
                confidence=0.0,
            )

        # Format context with source labels
        context_parts = []
        citations = []
        for i, doc in enumerate(retrieved_docs, 1):
            source_label = f"Source {i}"
            source_id = doc.get("chunk_id", f"doc_{i}")
            text = doc["text"]
            context_parts.append(f"[{source_label}] ({source_id}):\n{text}")
            citations.append((source_id, text[:200]))

        context = "\n\n".join(context_parts)

        prompt = GROUNDED_GENERATION_PROMPT.format(context=context, query=query)
        answer = self.llm.generate(prompt)

        # Check if the model declared insufficient evidence
        is_grounded = "insufficient evidence" not in answer.lower()

        return GroundedResponse(
            answer=answer,
            citations=citations,
            is_grounded=is_grounded,
            confidence=0.8 if is_grounded else 0.2,
        )
