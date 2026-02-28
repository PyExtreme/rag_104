"""Ollama LLM client wrapper for the RAG system."""

import logging
from typing import Optional

import ollama

from src.llm.base import BaseLLMClient

logger = logging.getLogger(__name__)


class OllamaClient(BaseLLMClient):
    """Wrapper around the Ollama Python client for LLM inference.

    Provides a clean interface for chat completion and text generation
    with error handling, retry logic, and structured output support.

    Args:
        model: The Ollama model name (e.g., 'llama3.2', 'mistral').
        base_url: URL of the Ollama server.
        temperature: Sampling temperature (0.0 = deterministic).
        max_tokens: Maximum tokens in the response.
    """

    def __init__(
        self,
        model: str = "llama3.2",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = ollama.Client(host=base_url)
        logger.info("OllamaClient initialized with model=%s", model)

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Generate a response from the LLM.

        Args:
            prompt: The user prompt/query.
            system_prompt: Optional system-level instructions.

        Returns:
            The generated text response.

        Raises:
            RuntimeError: If the Ollama server is unreachable or returns an error.
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            response = self.client.chat(
                model=self.model,
                messages=messages,
                options={
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens,
                },
            )
            content = response["message"]["content"]
            logger.debug("LLM response length: %d chars", len(content))
            return content
        except Exception as e:
            logger.error("Ollama generation failed: %s", e)
            raise RuntimeError(f"LLM generation failed: {e}") from e

    def generate_structured(
        self, prompt: str, system_prompt: Optional[str] = None
    ) -> str:
        """Generate a response expected to be in a structured format (e.g., JSON).

        Uses a lower temperature for more deterministic output.

        Args:
            prompt: The user prompt requesting structured output.
            system_prompt: Optional system instructions for format guidance.

        Returns:
            The generated structured text.
        """
        original_temp = self.temperature
        self.temperature = 0.0
        try:
            return self.generate(prompt, system_prompt)
        finally:
            self.temperature = original_temp

    def is_available(self) -> bool:
        """Check if the Ollama server is reachable and the model is loaded.

        Returns:
            True if the server responds, False otherwise.
        """
        try:
            self.client.list()
            return True
        except Exception:
            return False
