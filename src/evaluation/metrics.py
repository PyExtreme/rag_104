"""Evaluation metrics for RAG systems.

Implements key metrics:
- Faithfulness: Is the answer grounded in the retrieved context?
- Relevance: Are the retrieved documents relevant to the query?
- Answer quality: ROUGE scores between generated and reference answers.
"""

import logging
from dataclasses import dataclass

from rouge_score import rouge_scorer

logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """Container for evaluation metric scores.

    Attributes:
        faithfulness: Score 0-1: is the answer grounded in context?
        relevance: Score 0-1: are retrieved docs relevant to query?
        rouge_1: ROUGE-1 F1 score.
        rouge_l: ROUGE-L F1 score.
        has_citation: Whether the answer includes citations.
        details: Additional metric details.
    """

    faithfulness: float = 0.0
    relevance: float = 0.0
    rouge_1: float = 0.0
    rouge_l: float = 0.0
    has_citation: bool = False
    details: dict = None

    def __post_init__(self):
        if self.details is None:
            self.details = {}


class RAGEvaluator:
    """Evaluates RAG system outputs for faithfulness, relevance, and quality.

    Args:
        llm_client: Optional OllamaClient for LLM-as-judge evaluations.
    """

    def __init__(self, llm_client=None) -> None:
        self.llm = llm_client
        self.scorer = rouge_scorer.RougeScorer(
            ["rouge1", "rougeL"], use_stemmer=True
        )
        logger.info("RAGEvaluator initialized")

    def evaluate_faithfulness(
        self, answer: str, context: str
    ) -> float:
        """Score how well the answer is grounded in the provided context.

        Uses LLM-as-judge: asks the LLM to verify each claim in the answer
        against the context.

        Args:
            answer: The generated answer.
            context: The retrieved context used for generation.

        Returns:
            Faithfulness score between 0.0 and 1.0.
        """
        if not self.llm:
            logger.warning("No LLM client — skipping faithfulness eval")
            return 0.0

        prompt = f"""You are evaluating the faithfulness of an AI answer.

CONTEXT (source documents):
{context}

ANSWER:
{answer}

Score the faithfulness of the answer on a scale of 0 to 10:
- 10 = Every claim in the answer is directly supported by the context
- 5 = Some claims are supported, others are not verifiable from context
- 0 = The answer contradicts or fabricates information not in context

Return ONLY a single number (0-10), nothing else."""

        try:
            response = self.llm.generate(prompt)
            score = float(response.strip().split()[0]) / 10.0
            return max(0.0, min(1.0, score))
        except Exception as e:
            logger.error("Faithfulness evaluation failed: %s", e)
            return 0.0

    def evaluate_relevance(
        self, query: str, documents: list[str]
    ) -> float:
        """Score how relevant the retrieved documents are to the query.

        Args:
            query: The user query.
            documents: List of retrieved document texts.

        Returns:
            Average relevance score between 0.0 and 1.0.
        """
        if not self.llm or not documents:
            return 0.0

        scores = []
        for doc in documents:
            prompt = f"""Rate the relevance of this document to the query.

QUERY: {query}

DOCUMENT: {doc[:500]}

Score from 0-10 (10 = perfectly relevant, 0 = completely irrelevant).
Return ONLY a single number."""

            try:
                response = self.llm.generate(prompt)
                score = float(response.strip().split()[0]) / 10.0
                scores.append(max(0.0, min(1.0, score)))
            except Exception:
                scores.append(0.0)

        avg = sum(scores) / len(scores) if scores else 0.0
        logger.info("Relevance: %.3f (across %d docs)", avg, len(documents))
        return avg

    def evaluate_rouge(
        self, generated: str, reference: str
    ) -> dict[str, float]:
        """Compute ROUGE scores between generated and reference text.

        Args:
            generated: The system-generated answer.
            reference: The ground-truth reference answer.

        Returns:
            Dict with 'rouge1' and 'rougeL' F1 scores.
        """
        scores = self.scorer.score(reference, generated)
        return {
            "rouge1": scores["rouge1"].fmeasure,
            "rougeL": scores["rougeL"].fmeasure,
        }

    def full_evaluation(
        self,
        query: str,
        answer: str,
        context: str,
        retrieved_docs: list[str],
        reference_answer: str = "",
    ) -> EvaluationResult:
        """Run all evaluation metrics.

        Args:
            query: The user query.
            answer: The generated answer.
            context: The context passed to the LLM.
            retrieved_docs: The retrieved document texts.
            reference_answer: Optional ground-truth answer.

        Returns:
            EvaluationResult with all metric scores.
        """
        faithfulness = self.evaluate_faithfulness(answer, context)
        relevance = self.evaluate_relevance(query, retrieved_docs)

        rouge = {"rouge1": 0.0, "rougeL": 0.0}
        if reference_answer:
            rouge = self.evaluate_rouge(answer, reference_answer)

        has_citation = "[" in answer and "]" in answer

        return EvaluationResult(
            faithfulness=faithfulness,
            relevance=relevance,
            rouge_1=rouge["rouge1"],
            rouge_l=rouge["rougeL"],
            has_citation=has_citation,
            details={
                "num_retrieved": len(retrieved_docs),
                "answer_length": len(answer),
                "context_length": len(context),
            },
        )
