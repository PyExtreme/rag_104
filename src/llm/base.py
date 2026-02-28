"""Abstract base for LLM clients.

All LLM backends (Ollama, Groq, Gemini) implement this interface
so the rest of the pipeline is backend-agnostic.
"""

import logging
from abc import ABC, abstractmethod
from typing import Optional

logger = logging.getLogger(__name__)


class BaseLLMClient(ABC):
    """Abstract interface that every LLM backend must implement.

    The RAG pipeline depends ONLY on this interface — never on a
    concrete backend. This lets us swap Ollama (local) for Groq
    (free cloud) without touching any pipeline code.
    """

    @abstractmethod
    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Generate a text response.

        Args:
            prompt: The user prompt/query.
            system_prompt: Optional system-level instructions.

        Returns:
            The generated text.
        """

    def generate_structured(
        self, prompt: str, system_prompt: Optional[str] = None
    ) -> str:
        """Generate a response expected to be structured (JSON, etc.).

        Default: delegates to generate(). Subclasses may override
        to use lower temperature or format enforcement.
        """
        return self.generate(prompt, system_prompt)

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the backend is reachable."""
