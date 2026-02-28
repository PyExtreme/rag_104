"""LLM module — Multi-backend LLM client (Ollama local / Groq cloud)."""

import os
import logging

from src.llm.base import BaseLLMClient
from src.llm.ollama_client import OllamaClient
from src.llm.groq_client import GroqClient

logger = logging.getLogger(__name__)

__all__ = ["BaseLLMClient", "OllamaClient", "GroqClient", "create_llm_client"]


def create_llm_client(
    backend: str | None = None, **kwargs
) -> BaseLLMClient:
    """Factory: pick the right LLM backend automatically.

    Resolution order:
      1. Explicit ``backend`` argument ("ollama" or "groq")
      2. ``LLM_BACKEND`` environment variable
      3. If GROQ_API_KEY is set → Groq
      4. Else → Ollama (local)

    Returns:
        A ready-to-use LLM client.
    """
    backend = (backend or os.environ.get("LLM_BACKEND", "")).lower()

    if not backend:
        backend = "groq" if os.environ.get("GROQ_API_KEY") else "ollama"

    if backend == "groq":
        logger.info("Using Groq cloud LLM backend")
        return GroqClient(**kwargs)
    else:
        logger.info("Using Ollama local LLM backend")
        return OllamaClient(**kwargs)
