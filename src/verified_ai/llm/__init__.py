"""LLM client abstractions for local (Ollama) and cloud providers."""

from verified_ai.llm.base import LLMClient, LLMResponse, Message, MessageRole
from verified_ai.llm.hf_local import HuggingFaceLocalClient
from verified_ai.llm.ollama import OllamaClient
from verified_ai.llm.openai_compat import OpenAICompatibleClient

__all__ = [
    "HuggingFaceLocalClient",
    "LLMClient",
    "LLMResponse",
    "Message",
    "MessageRole",
    "OllamaClient",
    "OpenAICompatibleClient",
]
