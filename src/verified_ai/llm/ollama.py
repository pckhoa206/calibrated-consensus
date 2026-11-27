"""Asynchronous Ollama REST API client for local lightweight models."""

import time
from typing import Any

import httpx

from verified_ai.llm.base import LLMResponse, Message
from verified_ai.schemas import UsageMetrics


class OllamaClient:
    """Client calling Ollama's native `/api/chat` endpoint asynchronously."""

    def __init__(
        self,
        model: str = "qwen2.5:3b",
        base_url: str = "http://127.0.0.1:11434",
        timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._transport = transport

    async def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        json_mode: bool = False,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Send a non-streaming chat completion request to Ollama."""
        options: dict[str, Any] = {"temperature": temperature}
        if max_tokens is not None:
            options["num_predict"] = max_tokens

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": options,
        }
        if json_mode:
            payload["format"] = "json"

        start = time.perf_counter()
        async with httpx.AsyncClient(
            base_url=self.base_url,
            timeout=self.timeout,
            transport=self._transport,
        ) as client:
            response = await client.post("/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()
        latency_ms = (time.perf_counter() - start) * 1000.0

        content = data.get("message", {}).get("content", "")
        usage = UsageMetrics(
            model=self.model,
            prompt_tokens=int(data.get("prompt_eval_count", 0)),
            completion_tokens=int(data.get("eval_count", 0)),
            latency_ms=latency_ms,
            estimated_cost_usd=0.0,
        )
        return LLMResponse(
            content=content,
            usage=usage,
            finish_reason=data.get("done_reason"),
        )
