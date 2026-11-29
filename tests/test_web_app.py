"""Offline API tests for the FastAPI Calibrated Consensus Web Studio."""

import json
from pathlib import Path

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
