"""Core LLM client protocol and request/response models."""

from typing import Literal, Protocol

from pydantic import BaseModel

from verified_ai.schemas import UsageMetrics

MessageRole = Literal["system", "user", "assistant"]


class Message(BaseModel):
    """Single chat message passed to an LLM provider."""

    role: MessageRole
    content: str


class LLMResponse(BaseModel):
    """Normalized response returned by any LLM client implementation."""

    content: str
    usage: UsageMetrics
    finish_reason: str | None = None


class LLMClient(Protocol):
    """Structural interface for asynchronous LLM provider clients."""

    async def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        json_mode: bool = False,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Generate a completion for the given conversation messages."""
        ...
