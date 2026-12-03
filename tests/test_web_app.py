"""Offline API tests for the FastAPI Calibrated Consensus Web Studio."""

import asyncio
import importlib
import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from verified_ai.llm import LLMResponse, Message
from verified_ai.schemas import UsageMetrics
from verified_ai.web import create_app


class _MockWebLLMClient:
    """Deterministic fake client injected via client_factory for offline web tests."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    async def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        json_mode: bool = False,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        last_user = messages[-1].content
        if json_mode:
            payload = json.dumps(
                {
                    "answer": f"[{self.model_name}] Checked response for: {last_user[:40]}",
                    "code": None,
                    "abstained": "safe_join" in last_user,
                    "confidence_score": 0.9,
                    "untested_areas": [],
                }
            )
        else:
            payload = (
                "```python\n"
                "def add(a: int, b: int) -> int:\n"
                "    return a + b\n"
                "```\n\n"
                "```tests\n"
                "assert add(2, 3) == 5\n"
                "```"
            )
        return LLMResponse(
            content=payload,
            usage=UsageMetrics(
                model=self.model_name,
                prompt_tokens=25,
                completion_tokens=15,
                latency_ms=42.0,
                estimated_cost_usd=0.0,
            ),
            finish_reason="stop",
        )


def test_index_serves_html(tmp_path: Path) -> None:
    """GET / should serve the single-page Web Studio HTML with color-scheme meta."""
    app = create_app(
        client_factory=_MockWebLLMClient,
        feedback_path=tmp_path / "feedback.jsonl",
    )
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Calibrated Consensus" in resp.text
    assert 'meta name="color-scheme"' in resp.text


def test_ask_endpoint_baseline_and_deep(tmp_path: Path) -> None:
    """POST /api/ask should work for both baseline and deep modes with wall-clock timing."""
    app = create_app(
        client_factory=_MockWebLLMClient,
        feedback_path=tmp_path / "feedback.jsonl",
    )
    client = TestClient(app)

    r_base = client.post(
        "/api/ask",
        json={"prompt": "Dùng os.path.safe_join", "mode": "baseline", "model": "qwen2.5:3b"},
    )
    assert r_base.status_code == 200
    base_data = r_base.json()
    assert base_data["total_latency_ms"] >= 0.0
    assert "confidence" in base_data

    r_deep = client.post(
        "/api/ask",
        json={
            "prompt": "Hãy viết ví dụ dùng `os.path.safe_join` trong thư viện chuẩn.",
            "mode": "deep",
            "model": "qwen2.5:3b",
            "critic_model": "gemma3:4b",
        },
    )
    assert r_deep.status_code == 200
    deep_data = r_deep.json()
    assert deep_data["confidence"] == "verified"
    assert deep_data["confidence_score"] == 0.85
    assert any(c["source"] == "python:inspect:os.path.safe_join" for c in deep_data["claims"])


def test_compare_endpoint_returns_both_sides(tmp_path: Path) -> None:
    """POST /api/compare should return both baseline and verified payloads."""
    app = create_app(
        client_factory=_MockWebLLMClient,
        feedback_path=tmp_path / "feedback.jsonl",
    )
    client = TestClient(app)

    resp = client.post(
        "/api/compare",
        json={
            "prompt": "Write a Python function `add(a, b)`",
            "model": "qwen2.5:3b",
            "critic_model": "gemma3:4b",
            "verification_mode": "deep",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "baseline" in data and "verified" in data
    assert data["verified"]["execution_result"]["passed"] is True


def test_feedback_endpoint_persists_jsonl(tmp_path: Path) -> None:
    """POST /api/feedback should append a JSONL record cleanly."""
    fb_file = tmp_path / "feedback.jsonl"
    app = create_app(client_factory=_MockWebLLMClient, feedback_path=fb_file)
    client = TestClient(app)

    resp = client.post(
        "/api/feedback",
        json={
            "prompt": "Test prompt",
            "mode": "deep",
            "model": "qwen2.5:3b+gemma3:4b",
            "reason": "Edge case missing",
            "answer_preview": "Some preview",
        },
    )
    assert resp.status_code == 200
    assert resp.json() == {"saved": True}
    assert "path" not in resp.json()
    lines = fb_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["reason"] == "Edge case missing"


def test_unhandled_exception_returns_json_500(tmp_path: Path) -> None:
    """Unexpected backend errors should return sanitized JSON 500 with an opaque error_id."""

    def _broken_factory(model_name: str) -> _MockWebLLMClient:
        raise RuntimeError(f"Simulated crash for {model_name}")

    app = create_app(
        client_factory=_broken_factory,
        feedback_path=tmp_path / "feedback.jsonl",
    )
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post("/api/ask", json={"prompt": "Test crash", "mode": "baseline"})
    assert resp.status_code == 500
    data = resp.json()
    assert "Simulated crash" not in data["detail"]
    assert "error_id" in data
    assert isinstance(data["error_id"], str) and len(data["error_id"]) == 8
    assert data["error_id"] in data["detail"]


def _parse_sse_frames(body: str) -> tuple[list[tuple[str, dict[str, object]]], list[str]]:
    """Parse raw SSE body into `(event_name, json_data)` tuples and comment lines."""
    events: list[tuple[str, dict[str, object]]] = []
    comments: list[str] = []
    for raw_frame in body.split("\n\n"):
        frame = raw_frame.strip()
        if not frame:
            continue
        if frame.startswith(":"):
            comments.append(frame)
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in frame.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events, comments


def test_ask_endpoint_auto_mode(tmp_path: Path) -> None:
    """POST /api/ask with mode='auto' should route cleanly to FAST or DEEP."""
    app = create_app(
        client_factory=_MockWebLLMClient,
        feedback_path=tmp_path / "feedback.jsonl",
    )
    client = TestClient(app)
    resp = client.post(
        "/api/ask",
        json={"prompt": "json.dumps?", "mode": "auto", "model": "qwen2.5:3b"},
    )
    assert resp.status_code == 200
    assert "confidence" in resp.json()


def test_ask_stream_emits_headers_steps_and_result(tmp_path: Path) -> None:
    """POST /api/ask/stream should stream SSE headers, real step milestones, and final result."""
    app = create_app(
        client_factory=_MockWebLLMClient,
        feedback_path=tmp_path / "feedback.jsonl",
    )
    client = TestClient(app)

    with client.stream(
        "POST",
        "/api/ask/stream",
        json={
            "prompt": "Write a Python function `add(a, b)`",
            "mode": "deep",
            "model": "qwen2.5:3b",
            "critic_model": "gemma3:4b",
        },
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].lower() == "text/event-stream; charset=utf-8"
        assert resp.headers["cache-control"] == "no-cache"
        assert resp.headers["connection"] == "keep-alive"
        assert resp.headers["x-accel-buffering"] == "no"
        raw_body = "".join(resp.iter_text())

    events, _ = _parse_sse_frames(raw_body)
    step_events = [payload for name, payload in events if name == "step"]
    result_events = [payload for name, payload in events if name == "result"]

    assert len(step_events) >= 4
    assert all(
        {"node", "label", "status", "ms", "detail"} <= set(step.keys())
        for step in step_events
    )
    assert all(
        step["status"] in {"running", "done", "skipped", "failed"} for step in step_events
    )
    nodes = {str(step["node"]) for step in step_events}
    assert {"api_inspector", "round1", "sandbox", "referee", "calibrate"} <= nodes
    done_steps = [step for step in step_events if step["status"] == "done"]
    assert done_steps and all(isinstance(step["ms"], (int, float)) for step in done_steps)

    assert len(result_events) == 1
    result = result_events[0]
    assert result["confidence"] == "verified"
    assert result["confidence_score"] == 0.85
    assert result["execution_result"]["passed"] is True  # type: ignore[index]


@pytest.mark.parametrize("mode", ["baseline", "auto", "fast", "standard", "deep"])
def test_ask_stream_supports_all_modes(tmp_path: Path, mode: str) -> None:
    """POST /api/ask/stream should support baseline, auto, fast, standard, and deep modes."""
    app = create_app(
        client_factory=_MockWebLLMClient,
        feedback_path=tmp_path / "feedback.jsonl",
    )
    client = TestClient(app)

    with client.stream(
        "POST",
        "/api/ask/stream",
        json={"prompt": "Explain json.dumps", "mode": mode, "model": "qwen2.5:3b"},
    ) as resp:
        assert resp.status_code == 200
        raw_body = "".join(resp.iter_text())

    events, _ = _parse_sse_frames(raw_body)
    assert any(name == "step" for name, _ in events)
    result_events = [payload for name, payload in events if name == "result"]
    assert len(result_events) == 1
    assert "confidence" in result_events[0]


def test_ask_stream_emits_error_events(tmp_path: Path) -> None:
    """POST /api/ask/stream should emit SSE error frames for 503 network and 500 crashes."""

    class _NetworkFailingClient:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name

        async def generate(
            self,
            messages: list[Message],
            *,
            temperature: float = 0.0,
            json_mode: bool = False,
            max_tokens: int | None = None,
        ) -> LLMResponse:
            raise httpx.ConnectError("Ollama offline")

    app_503 = create_app(
        client_factory=_NetworkFailingClient,
        feedback_path=tmp_path / "feedback.jsonl",
    )
    client_503 = TestClient(app_503)
    with client_503.stream(
        "POST",
        "/api/ask/stream",
        json={"prompt": "Hello", "mode": "standard", "model": "qwen2.5:3b"},
    ) as resp:
        assert resp.status_code == 200
        body_503 = "".join(resp.iter_text())

    events_503, _ = _parse_sse_frames(body_503)
    err_503 = [payload for name, payload in events_503 if name == "error"]
    assert len(err_503) == 1
    assert err_503[0]["status_code"] == 503
    assert "Ollama" in str(err_503[0]["detail"])
    assert "127.0.0.1" not in str(err_503[0]["detail"])
    assert "Ollama offline" not in str(err_503[0]["detail"])

    def _crashing_factory(model_name: str) -> _MockWebLLMClient:
        raise RuntimeError(f"Simulated stream crash for {model_name}")

    app_500 = create_app(
        client_factory=_crashing_factory,
        feedback_path=tmp_path / "feedback.jsonl",
    )
    client_500 = TestClient(app_500)
    with client_500.stream(
        "POST",
        "/api/ask/stream",
        json={"prompt": "Hello", "mode": "baseline", "model": "qwen2.5:3b"},
    ) as resp:
        assert resp.status_code == 200
        body_500 = "".join(resp.iter_text())

    events_500, _ = _parse_sse_frames(body_500)
    err_500 = [payload for name, payload in events_500 if name == "error"]
    assert len(err_500) == 1
    assert err_500[0]["status_code"] == 500
    assert "Simulated stream crash" not in str(err_500[0]["detail"])
    assert "error_id" in err_500[0]
    assert isinstance(err_500[0]["error_id"], str) and len(err_500[0]["error_id"]) == 8
    assert str(err_500[0]["error_id"]) in str(err_500[0]["detail"])


def test_ask_stream_emits_keepalive_heartbeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /api/ask/stream should emit `: keep-alive` comments while idle."""
    web_app_module = importlib.import_module("verified_ai.web.app")
    monkeypatch.setattr(web_app_module, "_HEARTBEAT_INTERVAL_SECONDS", 0.02)

    class _SlowClient(_MockWebLLMClient):
        async def generate(
            self,
            messages: list[Message],
            *,
            temperature: float = 0.0,
            json_mode: bool = False,
            max_tokens: int | None = None,
        ) -> LLMResponse:
            await asyncio.sleep(0.06)
            return await super().generate(
                messages,
                temperature=temperature,
                json_mode=json_mode,
                max_tokens=max_tokens,
            )

    app = create_app(
        client_factory=_SlowClient,
        feedback_path=tmp_path / "feedback.jsonl",
    )
    client = TestClient(app)
    with client.stream(
        "POST",
        "/api/ask/stream",
        json={"prompt": "json.dumps?", "mode": "fast", "model": "qwen2.5:3b"},
    ) as resp:
        assert resp.status_code == 200
        raw_body = "".join(resp.iter_text())

    events, comments = _parse_sse_frames(raw_body)
    assert ": keep-alive" in comments
    assert any(name == "result" for name, _ in events)


def test_ask_stream_queues_and_returns_429_when_overloaded(tmp_path: Path) -> None:
    """Requests beyond max_concurrent should queue with SSE queue events; excess get HTTP 429."""

    async def _run() -> None:
        started_event = asyncio.Event()
        release_event = asyncio.Event()

        class _GatedClient(_MockWebLLMClient):
            async def generate(
                self,
                messages: list[Message],
                *,
                temperature: float = 0.0,
                json_mode: bool = False,
                max_tokens: int | None = None,
            ) -> LLMResponse:
                started_event.set()
                await release_event.wait()
                return await super().generate(
                    messages,
                    temperature=temperature,
                    json_mode=json_mode,
                    max_tokens=max_tokens,
                )

        app = create_app(
            client_factory=_GatedClient,
            feedback_path=tmp_path / "feedback.jsonl",
            max_concurrent_requests=1,
            max_queued_requests=1,
        )

        async def _stream_ask(client: httpx.AsyncClient, prompt: str) -> tuple[int, str]:
            async with client.stream(
                "POST",
                "/api/ask/stream",
                json={"prompt": prompt, "mode": "baseline", "model": "qwen2.5:3b"},
            ) as resp:
                body = await resp.aread()
                return resp.status_code, body.decode("utf-8")

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            task1 = asyncio.create_task(_stream_ask(client, "First prompt"))
            await asyncio.wait_for(started_event.wait(), timeout=2.0)

            task2 = asyncio.create_task(_stream_ask(client, "Second prompt"))
            for _ in range(40):
                health_mid = (await client.get("/api/health")).json()
                if health_mid["active_requests"] == 1 and health_mid["queued_requests"] == 1:
                    break
                await asyncio.sleep(0.01)

            assert health_mid["active_requests"] == 1
            assert health_mid["queued_requests"] == 1

            resp3 = await client.post(
                "/api/ask/stream",
                json={"prompt": "Third prompt", "mode": "baseline", "model": "qwen2.5:3b"},
            )
            assert resp3.status_code == 429
            assert "quá tải" in resp3.json()["detail"].lower()

            release_event.set()
            status1, body1 = await asyncio.wait_for(task1, timeout=5.0)
            status2, body2 = await asyncio.wait_for(task2, timeout=5.0)

            assert status1 == 200
            assert status2 == 200

            events1, _ = _parse_sse_frames(body1)
            events2, _ = _parse_sse_frames(body2)
            assert any(name == "result" for name, _ in events1)
            assert any(name == "result" for name, _ in events2)

            queue_steps = [
                payload
                for name, payload in events2
                if name == "step" and payload.get("node") == "queue"
            ]
            assert any(step.get("status") == "running" for step in queue_steps)
            assert any(step.get("status") == "done" for step in queue_steps)

            health_after = (await client.get("/api/health")).json()
            assert health_after["active_requests"] == 0
            assert health_after["queued_requests"] == 0

    asyncio.run(_run())


def test_app_lifespan_and_health_concurrency_fields(tmp_path: Path) -> None:
    """Entering TestClient context should run FastAPI lifespan and expose limiter stats."""
    app = create_app(
        client_factory=_MockWebLLMClient,
        feedback_path=tmp_path / "feedback.jsonl",
        max_concurrent_requests=3,
        max_queued_requests=7,
    )
    with TestClient(app) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["max_concurrent_requests"] == 3
        assert data["active_requests"] == 0
        assert data["queued_requests"] == 0
        assert "ollama_url" not in data
        assert "rate_limit_per_minute" not in data
        assert "max_queued_requests" not in data
        assert data["default_mode"] in {"auto", "baseline", "fast", "standard", "deep"}
        assert isinstance(data["expected_models"], list)
        assert isinstance(data["ollama_warming_up"], bool)
        provider_ids = [p["id"] for p in data["providers"]]
        assert provider_ids == [
            "ollama",
            "openrouter",
            "groq",
            "gemini",
            "openai_compatible",
        ]
        presets_by_id = {p["id"]: p for p in data["providers"]}
        assert presets_by_id["ollama"]["base_url"] is None
        assert presets_by_id["openai_compatible"]["base_url"] == ""
        for preset in data["providers"]:
            assert {
                "id",
                "label",
                "requires_api_key",
                "base_url",
                "default_model",
                "default_critic",
            } <= set(preset.keys())


def test_health_reports_ollama_warming_up_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """/api/health should report ollama_warming_up=True until all expected models exist."""
    monkeypatch.setenv("OLLAMA_WARMUP_MODELS", "qwen2.5:1.5b,llama3.2:1b")
    monkeypatch.setenv("DEFAULT_VERIFICATION_MODE", "standard")
    app = create_app(
        client_factory=_MockWebLLMClient,
        feedback_path=tmp_path / "feedback.jsonl",
    )
    client = TestClient(app)
    data = client.get("/api/health").json()
    assert data["default_mode"] == "standard"
    assert data["expected_models"] == ["qwen2.5:1.5b", "llama3.2:1b"]
    # Local Ollama is offline or missing the 1.5b/1b warmup models -> warming_up True.
    if not ({"qwen2.5:1.5b", "llama3.2:1b"} <= set(data["models"])):
        assert data["ollama_warming_up"] is True


def test_byok_missing_key_returns_400_across_endpoints(tmp_path: Path) -> None:
    """Cloud providers without X-LLM-API-Key header must fail fast with HTTP 400."""
    app = create_app(
        client_factory=_MockWebLLMClient,
        feedback_path=tmp_path / "feedback.jsonl",
    )
    client = TestClient(app)

    for path, body in [
        ("/api/ask", {"prompt": "Hi", "mode": "baseline", "provider": "groq", "model": "llama-3.1-8b-instant"}),
        ("/api/ask/stream", {"prompt": "Hi", "mode": "baseline", "provider": "openrouter", "model": "qwen/qwen-2.5-7b-instruct:free"}),
        ("/api/compare", {"prompt": "Hi", "provider": "gemini", "model": "gemini-2.5-flash-lite"}),
    ]:
        resp = client.post(path, json=body)
        assert resp.status_code == 400
        assert "X-LLM-API-Key" in resp.json()["detail"]


@pytest.mark.parametrize(
    "bad_url",
    [
        None,
        "",
        "ftp://example.com/v1",
        "file:///etc/passwd",
        "http://169.254.169.254/latest/meta-data",
        "http://metadata.google.internal/computeMetadata/v1",
    ],
)
def test_byok_custom_provider_rejects_invalid_or_metadata_base_url(
    tmp_path: Path, bad_url: str | None
) -> None:
    """openai_compatible must reject missing, non-http(s), and cloud metadata URLs with 400."""
    app = create_app(
        client_factory=_MockWebLLMClient,
        feedback_path=tmp_path / "feedback.jsonl",
    )
    client = TestClient(app)
    resp = client.post(
        "/api/ask",
        headers={"X-LLM-API-Key": "sk-test-123"},
        json={
            "prompt": "Hi",
            "mode": "baseline",
            "provider": "openai_compatible",
            "api_base_url": bad_url,
            "model": "gpt-4o-mini",
        },
    )
    assert resp.status_code == 400


def test_byok_header_flow_and_sse_stream_with_cloud_factory(tmp_path: Path) -> None:
    """Valid BYOK header should route /api/ask, /api/ask/stream, and /api/compare cleanly."""
    seen_calls: list[tuple[str, str, str, str]] = []

    def _fake_cloud_factory(
        provider: str, model_name: str, api_key: str, base_url: str
    ) -> _MockWebLLMClient:
        seen_calls.append((provider, model_name, api_key, base_url))
        return _MockWebLLMClient(model_name)

    app = create_app(
        client_factory=_MockWebLLMClient,
        cloud_client_factory=_fake_cloud_factory,
        feedback_path=tmp_path / "feedback.jsonl",
    )
    client = TestClient(app)

    with client.stream(
        "POST",
        "/api/ask/stream",
        headers={"X-LLM-API-Key": "sk-byok-secret"},
        json={
            "prompt": "Write a Python function `add(a, b)`",
            "mode": "fast",
            "provider": "groq",
            "model": "llama-3.1-8b-instant",
        },
    ) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())

    events, _ = _parse_sse_frames(body)
    assert any(name == "step" for name, _ in events)
    assert len([p for name, p in events if name == "result"]) == 1
    assert seen_calls == [
        ("groq", "llama-3.1-8b-instant", "sk-byok-secret", "https://api.groq.com/openai/v1")
    ]

    resp_custom = client.post(
        "/api/ask",
        headers={"X-LLM-API-Key": "sk-custom-key"},
        json={
            "prompt": "Explain json.dumps",
            "mode": "baseline",
            "provider": "openai_compatible",
            "api_base_url": "http://127.0.0.1:9999/v1/",
            "model": "custom-model",
        },
    )
    assert resp_custom.status_code == 200
    assert seen_calls[-1] == (
        "openai_compatible",
        "custom-model",
        "sk-custom-key",
        "http://127.0.0.1:9999/v1",
    )


def test_byok_upstream_401_and_429_map_cleanly_without_key_leak(tmp_path: Path) -> None:
    """Upstream cloud 401/403 should map to 401 and 429 to 429 without echoing X-LLM-API-Key."""
    secret = "sk-do-not-echo-this-key"

    def _make_failing_cloud_factory(status_code: int):
        class _StatusFailingClient:
            async def generate(
                self,
                messages: list[Message],
                *,
                temperature: float = 0.0,
                json_mode: bool = False,
                max_tokens: int | None = None,
            ) -> LLMResponse:
                del messages, temperature, json_mode, max_tokens
                req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
                resp = httpx.Response(status_code, request=req, text=f"denied {secret}")
                raise httpx.HTTPStatusError("upstream error", request=req, response=resp)

        def _factory(
            provider: str, model_name: str, api_key: str, base_url: str
        ) -> _StatusFailingClient:
            del provider, model_name, api_key, base_url
            return _StatusFailingClient()

        return _factory

    app_401 = create_app(
        cloud_client_factory=_make_failing_cloud_factory(401),
        feedback_path=tmp_path / "feedback.jsonl",
    )
    client_401 = TestClient(app_401)
    r401 = client_401.post(
        "/api/ask",
        headers={"X-LLM-API-Key": secret},
        json={"prompt": "Hi", "mode": "baseline", "provider": "groq", "model": "llama-3.1-8b-instant"},
    )
    assert r401.status_code == 401
    assert secret not in r401.text

    with client_401.stream(
        "POST",
        "/api/ask/stream",
        headers={"X-LLM-API-Key": secret},
        json={"prompt": "Hi", "mode": "baseline", "provider": "groq", "model": "llama-3.1-8b-instant"},
    ) as stream_resp:
        assert stream_resp.status_code == 200
        stream_body = "".join(stream_resp.iter_text())
    events, _ = _parse_sse_frames(stream_body)
    err_events = [p for name, p in events if name == "error"]
    assert len(err_events) == 1
    assert err_events[0]["status_code"] == 401
    assert secret not in stream_body

    app_429 = create_app(
        cloud_client_factory=_make_failing_cloud_factory(429),
        feedback_path=tmp_path / "feedback.jsonl",
    )
    r429 = TestClient(app_429).post(
        "/api/ask",
        headers={"X-LLM-API-Key": secret},
        json={"prompt": "Hi", "mode": "baseline", "provider": "groq", "model": "llama-3.1-8b-instant"},
    )
    assert r429.status_code == 429
    assert secret not in r429.text


def test_per_ip_rate_limiter_enforces_429_and_separates_ips(tmp_path: Path) -> None:
    """_PerIPRateLimiter should return 429 once a single IP exceeds rate_limit_per_minute."""
    app = create_app(
        client_factory=_MockWebLLMClient,
        feedback_path=tmp_path / "feedback.jsonl",
        rate_limit_per_minute=2,
    )
    client = TestClient(app)
    payload = {"prompt": "Hello", "mode": "baseline", "model": "qwen2.5:3b"}

    r1 = client.post("/api/ask", headers={"X-Forwarded-For": "203.0.113.10, 10.0.0.1"}, json=payload)
    r2 = client.post("/api/ask", headers={"X-Forwarded-For": "203.0.113.10"}, json=payload)
    r3 = client.post("/api/ask", headers={"X-Forwarded-For": "203.0.113.10"}, json=payload)
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 429

    # A different IP still has its own quota.
    r_other = client.post("/api/ask", headers={"X-Forwarded-For": "203.0.113.99"}, json=payload)
    assert r_other.status_code == 200


def test_feedback_endpoint_rate_limited_and_hides_filesystem_path(tmp_path: Path) -> None:
    """POST /api/feedback should omit filesystem paths and enforce per-IP rate limiting."""
    fb_file = tmp_path / "secret_dir" / "feedback.jsonl"
    app = create_app(
        client_factory=_MockWebLLMClient,
        feedback_path=fb_file,
        rate_limit_per_minute=2,
    )
    client = TestClient(app)
    payload = {
        "prompt": "Test prompt",
        "mode": "deep",
        "model": "qwen2.5:3b",
        "reason": "Wrong answer",
        "answer_preview": "Preview",
    }
    headers = {"X-Forwarded-For": "198.51.100.20"}

    r1 = client.post("/api/feedback", headers=headers, json=payload)
    r2 = client.post("/api/feedback", headers=headers, json=payload)
    r3 = client.post("/api/feedback", headers=headers, json=payload)

    assert r1.status_code == 200
    assert r1.json() == {"saved": True}
    assert "secret_dir" not in r1.text
    assert r2.status_code == 200
    assert r3.status_code == 429


def test_ollama_and_cloud_503_errors_do_not_leak_internal_details(tmp_path: Path) -> None:
    """Upstream 503 responses must not expose internal Ollama URLs or raw socket exceptions."""

    class _OllamaOfflineClient:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name

        async def generate(
            self,
            messages: list[Message],
            *,
            temperature: float = 0.0,
            json_mode: bool = False,
            max_tokens: int | None = None,
        ) -> LLMResponse:
            del messages, temperature, json_mode, max_tokens
            raise httpx.ConnectError("Connection refused to http://127.0.0.1:11434/api/chat")

    app_ollama = create_app(
        client_factory=_OllamaOfflineClient,
        feedback_path=tmp_path / "feedback.jsonl",
    )
    resp_ollama = TestClient(app_ollama).post(
        "/api/ask",
        json={"prompt": "Hello", "mode": "baseline", "model": "qwen2.5:3b"},
    )
    assert resp_ollama.status_code == 503
    detail_ollama = resp_ollama.json()["detail"]
    assert "127.0.0.1" not in detail_ollama
    assert "Connection refused" not in detail_ollama
    assert "Ollama" in detail_ollama

    class _Cloud500Client:
        async def generate(
            self,
            messages: list[Message],
            *,
            temperature: float = 0.0,
            json_mode: bool = False,
            max_tokens: int | None = None,
        ) -> LLMResponse:
            del messages, temperature, json_mode, max_tokens
            raise httpx.ConnectError("internal-proxy.corp:8443 TLS failure sk-secret-xyz")

    app_cloud = create_app(
        cloud_client_factory=lambda _p, _m, _k, _b: _Cloud500Client(),
        feedback_path=tmp_path / "feedback.jsonl",
    )
    resp_cloud = TestClient(app_cloud).post(
        "/api/ask",
        headers={"X-LLM-API-Key": "sk-secret-xyz"},
        json={
            "prompt": "Hello",
            "mode": "baseline",
            "provider": "groq",
            "model": "llama-3.1-8b-instant",
        },
    )
    assert resp_cloud.status_code == 503
    detail_cloud = resp_cloud.json()["detail"]
    assert "internal-proxy.corp" not in detail_cloud
    assert "sk-secret-xyz" not in detail_cloud
    assert "ConnectError" not in detail_cloud


def test_configurable_api_docs_flag_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Swagger/ReDoc/OpenAPI endpoints should be toggled cleanly by enable_api_docs and env."""
    app_disabled = create_app(
        client_factory=_MockWebLLMClient,
        feedback_path=tmp_path / "feedback.jsonl",
        enable_api_docs=False,
    )
    client_disabled = TestClient(app_disabled)
    assert client_disabled.get("/docs").status_code == 404
    assert client_disabled.get("/redoc").status_code == 404
    assert client_disabled.get("/openapi.json").status_code == 404

    app_enabled = create_app(
        client_factory=_MockWebLLMClient,
        feedback_path=tmp_path / "feedback.jsonl",
        enable_api_docs=True,
    )
    client_enabled = TestClient(app_enabled)
    assert client_enabled.get("/openapi.json").status_code == 200
    assert client_enabled.get("/docs").status_code == 200

    monkeypatch.setenv("ENABLE_API_DOCS", "false")
    app_env_disabled = create_app(
        client_factory=_MockWebLLMClient,
        feedback_path=tmp_path / "feedback.jsonl",
    )
    client_env = TestClient(app_env_disabled)
    assert client_env.get("/docs").status_code == 404
    assert client_env.get("/redoc").status_code == 404
    assert client_env.get("/openapi.json").status_code == 404


def test_security_response_headers_present(tmp_path: Path) -> None:
    """All responses (including index, health, and 500 errors) should include security headers."""

    def _broken_factory(model_name: str) -> _MockWebLLMClient:
        raise RuntimeError(f"boom {model_name}")

    app = create_app(
        client_factory=_broken_factory,
        feedback_path=tmp_path / "feedback.jsonl",
    )
    client = TestClient(app, raise_server_exceptions=False)

    for resp in [
        client.get("/"),
        client.get("/api/health"),
        client.post("/api/ask", json={"prompt": "Hi", "mode": "baseline"}),
    ]:
        assert resp.headers.get("x-content-type-options") == "nosniff"
        assert resp.headers.get("referrer-policy") == "no-referrer"
        assert resp.headers.get("x-frame-options") == "SAMEORIGIN"
