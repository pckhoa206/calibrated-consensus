"""Offline unit tests for OpenAICompatibleClient using httpx.MockTransport."""

import asyncio
import json

import httpx
import pytest

from verified_ai.llm import LLMClient, Message, OpenAICompatibleClient


def test_openai_compat_generate_basic_and_headers() -> None:
    """OpenAICompatibleClient should POST /chat/completions with Bearer auth and parse usage."""
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["x_title"] = request.headers.get("x-title")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-123",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hello world"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 21, "completion_tokens": 7},
            },
        )

    secret = "sk-test-secret-999"
    client: LLMClient = OpenAICompatibleClient(
        model="llama-3.1-8b-instant",
        api_key=secret,
        base_url="https://api.groq.com/openai/v1/",
        transport=httpx.MockTransport(handler),
        extra_headers={"X-Title": "Calibrated Consensus"},
    )

    result = asyncio.run(
        client.generate(
            [
                Message(role="system", content="Be concise."),
                Message(role="user", content="Say hi"),
            ],
            temperature=0.3,
            max_tokens=256,
        )
    )

    assert captured["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert captured["auth"] == f"Bearer {secret}"
    assert captured["x_title"] == "Calibrated Consensus"
    assert captured["body"] == {
        "model": "llama-3.1-8b-instant",
        "messages": [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Say hi"},
        ],
        "temperature": 0.3,
        "max_tokens": 256,
    }
    assert result.content == "Hello world"
    assert result.finish_reason == "stop"
    assert result.usage.model == "llama-3.1-8b-instant"
    assert result.usage.prompt_tokens == 21
    assert result.usage.completion_tokens == 7
    assert result.usage.latency_ms >= 0.0
    assert secret not in repr(client)
    assert secret not in result.usage.model_dump_json()


def test_openai_compat_json_mode_and_400_fallback() -> None:
    """When json_mode=True triggers 400/422, client should retry without response_format."""
    seen_payloads: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if "response_format" in body:
            return httpx.Response(400, json={"error": {"message": "response_format unsupported"}})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": '{"ok": true}'},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 11, "completion_tokens": 4},
            },
        )

    client = OpenAICompatibleClient(
        model="demo-model",
        api_key="sk-key",
        base_url="https://api.example.com/v1",
        transport=httpx.MockTransport(handler),
        max_retries=2,
        retry_backoff_seconds=0.0,
    )
    res = asyncio.run(
        client.generate([Message(role="user", content="JSON please")], json_mode=True)
    )
    assert len(seen_payloads) == 2
    assert seen_payloads[0].get("response_format") == {"type": "json_object"}
    assert "response_format" not in seen_payloads[1]
    assert res.content == '{"ok": true}'


def test_openai_compat_retries_5xx_and_drops_json_format_on_final_attempt() -> None:
    """Repeated 5xx in json_mode should retry and omit response_format on final attempt."""
    seen_payloads: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if "response_format" in body:
            return httpx.Response(502, json={"error": "upstream gateway error"})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": '{"answer": "ok"}'},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    client = OpenAICompatibleClient(
        model="demo-model",
        api_key="sk-key",
        base_url="https://api.example.com/v1",
        transport=httpx.MockTransport(handler),
        max_retries=2,
        retry_backoff_seconds=0.0,
    )
    res = asyncio.run(client.generate([Message(role="user", content="hi")], json_mode=True))
    assert len(seen_payloads) == 3
    assert "response_format" in seen_payloads[0]
    assert "response_format" in seen_payloads[1]
    assert "response_format" not in seen_payloads[2]
    assert res.content == '{"answer": "ok"}'


def test_openai_compat_retries_timeout_and_never_leaks_key_on_401() -> None:
    """TimeoutException should retry; 401 should fail immediately without leaking api_key."""
    attempts = 0

    def timeout_then_ok(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "text", "text": "recovered"}],
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 4, "completion_tokens": 1},
            },
        )

    client_ok = OpenAICompatibleClient(
        model="demo-model",
        api_key="sk-super-secret-token",
        base_url="https://api.example.com/v1",
        transport=httpx.MockTransport(timeout_then_ok),
        max_retries=2,
        retry_backoff_seconds=0.0,
    )
    res = asyncio.run(client_ok.generate([Message(role="user", content="hi")]))
    assert attempts == 2
    assert res.content == "recovered"

    auth_calls = 0

    def unauthorized(_request: httpx.Request) -> httpx.Response:
        nonlocal auth_calls
        auth_calls += 1
        return httpx.Response(401, json={"error": {"message": "Invalid API key"}})

    secret = "sk-never-leak-this-value"
    client_401 = OpenAICompatibleClient(
        model="demo-model",
        api_key=secret,
        base_url="https://api.example.com/v1",
        transport=httpx.MockTransport(unauthorized),
        max_retries=2,
        retry_backoff_seconds=0.0,
    )
    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        asyncio.run(client_401.generate([Message(role="user", content="hi")]))
    assert auth_calls == 1
    assert secret not in str(exc_info.value)


def test_openai_compat_reuses_injected_http_client() -> None:
    """Injected shared httpx.AsyncClient should be reused across calls and remain open."""
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"role": "assistant", "content": f"reply-{calls}"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2},
            },
        )

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as shared:
            client = OpenAICompatibleClient(
                model="qwen/qwen-2.5-7b-instruct:free",
                api_key="sk-shared",
                base_url="https://openrouter.ai/api/v1",
                http_client=shared,
            )
            r1 = await client.generate([Message(role="user", content="1")])
            r2 = await client.generate([Message(role="user", content="2")])
            assert r1.content == "reply-1"
            assert r2.content == "reply-2"
            assert shared.is_closed is False

    asyncio.run(_run())
    assert calls == 2
