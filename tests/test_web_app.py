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
    assert resp.json()["saved"] is True
    lines = fb_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["reason"] == "Edge case missing"


def test_unhandled_exception_returns_json_500(tmp_path: Path) -> None:
    """Unexpected backend errors should still serialize as JSON with `detail`."""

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
    assert "Simulated crash" in data["detail"]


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
    assert "Simulated stream crash" in str(err_500[0]["detail"])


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
        assert data["max_queued_requests"] == 7
        assert data["active_requests"] == 0
        assert data["queued_requests"] == 0
