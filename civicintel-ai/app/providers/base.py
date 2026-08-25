"""
CivicIntel AI Engine - Inference Provider Abstractions

Defines abstract base classes for model inference, ensuring model family independence
and decoupling business logic from proprietary or vendor-specific LLM backends.
"""

from abc import ABC, abstractmethod
from typing import Any, Sequence


class EmbeddingProvider(ABC):
    """Abstract interface for vector embedding inference providers."""

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a sequence of text strings into vector representations."""
        raise NotImplementedError


class LLMProvider(ABC):
    """Abstract interface for Large Language Model reasoning providers."""

    @abstractmethod
    def generate(self, prompt: str, **kwargs: Any) -> str:
        """Generate text completion from a prompt string."""
        raise NotImplementedError

