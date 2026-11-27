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
    """Non-2xx responses from Ollama must raise httpx.HTTPStatusError."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "model not found"})

    client = OllamaClient(transport=httpx.MockTransport(handler))
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(client.generate([Message(role="user", content="hi")]))
