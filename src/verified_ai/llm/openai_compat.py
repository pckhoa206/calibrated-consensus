"""Asynchronous OpenAI-compatible Chat Completions client (OpenRouter, Groq, Gemini, custom)."""

import asyncio
import time
from typing import Any

import httpx

from verified_ai.llm.base import LLMResponse, Message
from verified_ai.schemas import UsageMetrics


class OpenAICompatibleClient:
    """Async client calling `POST {base_url}/chat/completions` with Bearer auth."""

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str,
        *,
        timeout: float = 120.0,
        transport: httpx.AsyncBaseTransport | None = None,
        max_retries: int = 2,
        retry_backoff_seconds: float = 0.5,
        http_client: httpx.AsyncClient | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.model = model
        self._api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._transport = transport
        self.max_retries = max(0, max_retries)
        self.retry_backoff_seconds = max(0.0, retry_backoff_seconds)
        self._http_client = http_client
        self._extra_headers = dict(extra_headers) if extra_headers else {}

    def __repr__(self) -> str:
        return (
            f"OpenAICompatibleClient(model={self.model!r}, base_url={self.base_url!r})"
        )

    def _build_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._extra_headers:
            headers.update(self._extra_headers)
        headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    async def _send_with_retries(
        self,
        client: httpx.AsyncClient,
        url: str,
        base_payload: dict[str, Any],
        *,
        json_mode: bool,
    ) -> dict[str, Any]:
        headers = self._build_headers()
        last_exc: Exception | None = None
        saw_5xx = False
        drop_json_format = False

        for attempt in range(self.max_retries + 1):
            payload = dict(base_payload)
            is_final_attempt = attempt == self.max_retries
            use_json_format = (
                json_mode
                and not drop_json_format
                and not (is_final_attempt and saw_5xx)
            )
            if use_json_format:
                payload["response_format"] = {"type": "json_object"}

            try:
                response = await client.post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=self.timeout,
                )
                if response.status_code >= 500:
                    saw_5xx = True
                    response.raise_for_status()
                if response.status_code in {400, 422} and use_json_format:
                    drop_json_format = True
                    response.raise_for_status()
                response.raise_for_status()
                data = response.json()
                if not isinstance(data, dict):
                    raise TypeError("OpenAI-compatible endpoint returned non-object JSON.")
                return data
            except (httpx.TimeoutException, httpx.HTTPStatusError) as exc:
                is_json_fallback_retry = (
                    isinstance(exc, httpx.HTTPStatusError)
                    and exc.response.status_code in {400, 422}
                    and use_json_format
                )
                is_retryable = (
                    isinstance(exc, httpx.TimeoutException)
                    or is_json_fallback_retry
                    or (
                        isinstance(exc, httpx.HTTPStatusError)
                        and exc.response.status_code >= 500
                    )
                )
                last_exc = exc
                if not is_retryable or is_final_attempt:
                    raise
                if not is_json_fallback_retry and self.retry_backoff_seconds > 0:
                    await asyncio.sleep(self.retry_backoff_seconds * (attempt + 1))

        assert last_exc is not None
        raise last_exc

    @staticmethod
    def _extract_content(choice: dict[str, Any]) -> str:
        message = choice.get("message")
        if not isinstance(message, dict):
            return ""
        raw_content = message.get("content", "")
        if raw_content is None:
            return ""
        if isinstance(raw_content, list):
            parts: list[str] = []
            for item in raw_content:
                if isinstance(item, dict) and item.get("text") is not None:
                    parts.append(str(item["text"]))
            return "".join(parts)
        return str(raw_content)

    async def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        json_mode: bool = False,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Send a chat completion request to an OpenAI-compatible provider."""
        base_payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
        }
        if max_tokens is not None:
            base_payload["max_tokens"] = max_tokens

        start = time.perf_counter()
        if self._http_client is not None:
            data = await self._send_with_retries(
                self._http_client,
                f"{self.base_url}/chat/completions",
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
                    "/chat/completions",
                    base_payload,
                    json_mode=json_mode,
                )

        latency_ms = (time.perf_counter() - start) * 1000.0
        choices = data.get("choices")
        first_choice = (
            choices[0]
            if isinstance(choices, list) and choices and isinstance(choices[0], dict)
            else {}
        )
        content = self._extract_content(first_choice)
        finish_reason_raw = first_choice.get("finish_reason")
        finish_reason = str(finish_reason_raw) if finish_reason_raw is not None else None

        usage_raw = data.get("usage")
        usage_dict = usage_raw if isinstance(usage_raw, dict) else {}
        usage = UsageMetrics(
            model=self.model,
            prompt_tokens=int(usage_dict.get("prompt_tokens") or 0),
            completion_tokens=int(usage_dict.get("completion_tokens") or 0),
            latency_ms=latency_ms,
            estimated_cost_usd=0.0,
        )
        return LLMResponse(
            content=content,
            usage=usage,
            finish_reason=finish_reason,
        )
