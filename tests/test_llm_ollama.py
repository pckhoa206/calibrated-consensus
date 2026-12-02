"""Unit tests for the asynchronous Ollama LLM client using httpx.MockTransport."""

import asyncio
import json

import httpx
import pytest

from verified_ai.llm import LLMClient, Message, OllamaClient


def test_ollama_client_generate_basic() -> None:
    """OllamaClient should send expected payload and parse content + usage metrics."""
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5:3b",
                "message": {"role": "assistant", "content": "OK"},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 18,
                "eval_count": 2,
            },
        )

    client: LLMClient = OllamaClient(
        model="qwen2.5:3b",
        base_url="http://127.0.0.1:11434/",
        transport=httpx.MockTransport(handler),
    )

    result = asyncio.run(
        client.generate(
            [
                Message(role="system", content="Be concise."),
                Message(role="user", content="Say OK"),
            ],
            temperature=0.2,
        )
    )

    assert captured["url"] == "http://127.0.0.1:11434/api/chat"
    assert captured["body"] == {
        "model": "qwen2.5:3b",
        "messages": [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Say OK"},
        ],
        "stream": False,
        "options": {"temperature": 0.2},
    }
    assert result.content == "OK"
    assert result.finish_reason == "stop"
    assert result.usage.model == "qwen2.5:3b"
    assert result.usage.prompt_tokens == 18
    assert result.usage.completion_tokens == 2
    assert result.usage.latency_ms >= 0.0
    assert result.usage.estimated_cost_usd == 0.0


def test_ollama_client_json_mode_and_max_tokens() -> None:
    """json_mode=True and max_tokens should map to Ollama format='json' and num_predict."""
    captured_body: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": '{"ok": true}'},
                "done_reason": "length",
                "prompt_eval_count": 10,
                "eval_count": 5,
            },
        )

    client = OllamaClient(transport=httpx.MockTransport(handler))
    result = asyncio.run(
        client.generate(
            [Message(role="user", content="Return JSON")],
            json_mode=True,
            max_tokens=128,
        )
    )

    assert captured_body["format"] == "json"
    assert captured_body["options"] == {"temperature": 0.0, "num_predict": 128}
    assert result.content == '{"ok": true}'
    assert result.finish_reason == "length"


def test_ollama_client_http_error_propagates() -> None:
    """Non-2xx responses from Ollama must raise httpx.HTTPStatusError after retries."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "model not found"})

    client = OllamaClient(
        transport=httpx.MockTransport(handler),
        max_retries=2,
        retry_backoff_seconds=0.0,
    )
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(client.generate([Message(role="user", content="hi")]))


def test_ollama_client_retries_on_500_and_falls_back_from_json_mode() -> None:
    """After 5xx in json_mode, final retry should omit format='json' and succeed."""
    seen_payloads: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if "format" in body:
            return httpx.Response(500, json={"error": "grammar sampler crash"})
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": '{"answer": "ok"}'},
                "done_reason": "stop",
                "prompt_eval_count": 12,
                "eval_count": 6,
            },
        )

    client = OllamaClient(
        transport=httpx.MockTransport(handler),
        max_retries=2,
        retry_backoff_seconds=0.0,
    )
    result = asyncio.run(
        client.generate([Message(role="user", content="Return JSON")], json_mode=True)
    )

    assert len(seen_payloads) == 3
    assert seen_payloads[0].get("format") == "json"
    assert seen_payloads[1].get("format") == "json"
    assert "format" not in seen_payloads[2]
    assert result.content == '{"answer": "ok"}'


def test_ollama_client_reuses_injected_shared_http_client() -> None:
    """Injected shared httpx.AsyncClient should be reused across calls and remain open."""
    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": f"reply-{call_count}"},
                "done_reason": "stop",
                "prompt_eval_count": 5,
                "eval_count": 2,
            },
        )

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as shared_client:
            client = OllamaClient(
                base_url="http://127.0.0.1:11434",
                http_client=shared_client,
            )
            r1 = await client.generate([Message(role="user", content="1")])
            r2 = await client.generate([Message(role="user", content="2")])
            assert r1.content == "reply-1"
            assert r2.content == "reply-2"
            assert shared_client.is_closed is False

    asyncio.run(_run())
    assert call_count == 2
