"""Groq cloud LLM client — free tier, incredibly fast inference.

Groq offers a generous free tier:
  • ~30 requests/min for most models
  • Models: llama-3.3-70b-versatile, llama-3.1-8b-instant,
            mixtral-8x7b-32768, gemma2-9b-it
  • Sub-second latency (LPU hardware)

Get a free API key: https://console.groq.com/keys
"""

import logging
import os
from typing import Optional

from src.llm.base import BaseLLMClient

logger = logging.getLogger(__name__)


class GroqClient(BaseLLMClient):
    """Wrapper around the Groq REST API.

    Uses the lightweight ``groq`` Python package.

    Args:
        model: Groq model identifier.
        api_key: Groq API key (falls back to GROQ_API_KEY env var).
        temperature: Sampling temperature.
        max_tokens: Maximum tokens in the response.
    """

    # Models available on Groq free tier (as of 2025)
    RECOMMENDED_MODELS = [
        "llama-3.3-70b-versatile",   # Best quality, 30 RPM free
        "llama-3.1-8b-instant",      # Fast, 30 RPM free
        "mixtral-8x7b-32768",        # Long context, 30 RPM free
        "gemma2-9b-it",              # Google Gemma, 30 RPM free
    ]

    def __init__(
        self,
        model: str = "llama-3.3-70b-versatile",
        api_key: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._api_key = api_key or os.environ.get("GROQ_API_KEY", "")

        if not self._api_key:
            logger.warning(
                "No GROQ_API_KEY found. Set it via env var or pass api_key=."
            )

        # Lazy import — only needed when this backend is selected
        try:
            from groq import Groq

            self._client = Groq(api_key=self._api_key)
            logger.info("GroqClient initialised with model=%s", model)
        except ImportError:
            logger.error("'groq' package not installed. Run: pip install groq")
            self._client = None

    # ------------------------------------------------------------------
    # BaseLLMClient interface
    # ------------------------------------------------------------------

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Call Groq chat completions endpoint."""
        if self._client is None:
            raise RuntimeError("Groq client not initialised (missing package).")

        messages: list[dict] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            content = response.choices[0].message.content
            logger.debug("Groq response length: %d chars", len(content))
            return content
        except Exception as e:
            logger.error("Groq generation failed: %s", e)
            raise RuntimeError(f"LLM generation failed: {e}") from e

    def generate_structured(
        self, prompt: str, system_prompt: Optional[str] = None
    ) -> str:
        """Generate with temperature=0 for deterministic structured output."""
        original = self.temperature
        self.temperature = 0.0
        try:
            return self.generate(prompt, system_prompt)
        finally:
            self.temperature = original

    def is_available(self) -> bool:
        """Quick health check — try a tiny completion."""
        if not self._client or not self._api_key:
            return False
        try:
            self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=5,
            )
            return True
        except Exception:
            return False
