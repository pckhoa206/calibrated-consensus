"""LLM client abstractions for local (Ollama) and cloud providers."""

from verified_ai.llm.base import LLMClient, LLMResponse, Message, MessageRole
from verified_ai.llm.ollama import OllamaClient

__all__ = [
    "LLMClient",
    "LLMResponse",
    "Message",
    "MessageRole",
    "OllamaClient",
]
