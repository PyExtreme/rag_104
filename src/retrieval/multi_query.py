"""Multi-query retrieval — LLM-based query expansion.

The key insight: a single user query often captures only ONE
perspective of the information need. Multi-query expansion uses the
LLM to generate alternative phrasings, improving recall significantly.
"""

import logging
import re
from typing import Optional

from src.llm.base import BaseLLMClient

logger = logging.getLogger(__name__)

MULTI_QUERY_PROMPT = """You are an expert at information retrieval.
Given a user question, generate {n} different versions of the question
that capture different perspectives or phrasings of the same information need.

Each question should approach the topic from a slightly different angle
to help retrieve a broader set of relevant documents.

Return ONLY the questions, one per line, numbered 1. 2. 3. etc.
Do not include any other text.

Original question: {query}"""


class MultiQueryExpander:
    """Expands a single query into multiple reformulations using an LLM.

    This improves retrieval recall by searching with multiple perspectives
    of the same information need.

    Args:
        llm_client: A BaseLLMClient instance for query generation.
        num_expansions: Number of alternative queries to generate.
    """

    def __init__(
        self,
        llm_client: BaseLLMClient,
        num_expansions: int = 3,
    ) -> None:
        self.llm = llm_client
        self.num_expansions = num_expansions
        logger.info("MultiQueryExpander initialized with %d expansions", num_expansions)

    def expand(self, query: str) -> list[str]:
        """Generate multiple versions of the input query.

        Args:
            query: The original user query.

        Returns:
            A list containing the original query + generated alternatives.
        """
        prompt = MULTI_QUERY_PROMPT.format(n=self.num_expansions, query=query)

        try:
            response = self.llm.generate(prompt)
            expanded = self._parse_queries(response)
            # Always include the original query
            all_queries = [query] + [q for q in expanded if q != query]
            logger.info("Expanded '%s' into %d queries", query[:50], len(all_queries))
            return all_queries
        except Exception as e:
            logger.warning("Query expansion failed, using original: %s", e)
            return [query]

    @staticmethod
    def _parse_queries(response: str) -> list[str]:
        """Parse numbered queries from LLM response."""
        lines = response.strip().split("\n")
        queries = []
        for line in lines:
            # Remove numbering like "1.", "2)", "- " etc.
            cleaned = re.sub(r"^\s*[\d]+[.)]\s*", "", line).strip()
            cleaned = re.sub(r"^\s*[-•]\s*", "", cleaned).strip()
            if cleaned and len(cleaned) > 10:
                queries.append(cleaned)
        return queries
