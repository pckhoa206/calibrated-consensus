"""Asynchronous Ollama REST API client for local lightweight models."""

import asyncio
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
        timeout: float = 120.0,
        transport: httpx.AsyncBaseTransport | None = None,
        max_retries: int = 2,
        retry_backoff_seconds: float = 0.5,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._transport = transport
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self._http_client = http_client

    async def _send_with_retries(
        self,
        client: httpx.AsyncClient,
        url: str,
        base_payload: dict[str, Any],
        *,
        json_mode: bool,
    ) -> dict[str, Any]:
        last_exc: Exception | None = None
        saw_5xx = False

        for attempt in range(self.max_retries + 1):
            payload = dict(base_payload)
            is_final_attempt = attempt == self.max_retries
            if json_mode and not (is_final_attempt and saw_5xx):
                payload["format"] = "json"

            try:
                response = await client.post(url, json=payload, timeout=self.timeout)
                if response.status_code >= 500:
                    saw_5xx = True
                    response.raise_for_status()
                response.raise_for_status()
                return dict(response.json())
            except (httpx.TimeoutException, httpx.HTTPStatusError) as exc:
                is_retryable = isinstance(exc, httpx.TimeoutException) or (
                    isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code >= 500
                )
                last_exc = exc
                if not is_retryable or is_final_attempt:
                    raise
                if self.retry_backoff_seconds > 0:
                    await asyncio.sleep(self.retry_backoff_seconds * (attempt + 1))

        assert last_exc is not None
        raise last_exc

    async def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        json_mode: bool = False,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Send a non-streaming chat completion request to Ollama with bounded retries."""
        options: dict[str, Any] = {"temperature": temperature}
        if max_tokens is not None:
            options["num_predict"] = max_tokens

        base_payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": options,
        }

        start = time.perf_counter()
        if self._http_client is not None:
            data = await self._send_with_retries(
                self._http_client,
                f"{self.base_url}/api/chat",
                base_payload,
                json_mode=json_mode,
            )
        else:
            async with httpx.AsyncClient(
                base_url=self.base_url,
                timeout=self.timeout,
                transport=self._transport,
            ) as client:
                data = await self._send_with_retries(
                    client,
                    "/api/chat",
                    base_payload,
                    json_mode=json_mode,
                )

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
