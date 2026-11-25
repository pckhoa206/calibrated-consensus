"""Tests for configuration loading and core Pydantic schemas."""

import pytest
from pydantic import ValidationError

from verified_ai.config import load_settings
from verified_ai.schemas import (
    Claim,
    ClaimStatus,
    ConfidenceLevel,
    ExecutionResult,
    UsageMetrics,
    VerifiedResponse,
)


def test_load_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """load_settings should return expected defaults when env vars are unset."""
    for key in (
        "OLLAMA_BASE_URL",
        "LOCAL_MODEL",
        "CLOUD_PROVIDER",
        "CLOUD_MODEL",
        "GEMINI_API_KEY",
        "MAX_VERIFICATION_COST_MULTIPLIER",
        "SANDBOX_TIMEOUT_SECONDS",
    ):
        monkeypatch.delenv(key, raising=False)

    settings = load_settings()
    assert settings.ollama_base_url == "http://127.0.0.1:11434"
    assert settings.local_model == "qwen2.5:3b"
    assert settings.cloud_provider == "gemini"
    assert settings.cloud_model == "gemini-2.5-flash"
    assert settings.max_verification_cost_multiplier == 3.0
    assert settings.sandbox_timeout_seconds == 10


def test_verified_response_valid_construction() -> None:
    """VerifiedResponse should accept valid nested claims, execution result, and usage."""
    resp = VerifiedResponse(
        answer="Hàm `add` cộng hai số nguyên và đã qua unit test.",
        code="def add(a: int, b: int) -> int:\n    return a + b\n",
        confidence=ConfidenceLevel.VERIFIED,
        confidence_score=0.95,
        claims=[
            Claim(
                text="add(2, 3) trả về 5",
                status=ClaimStatus.VERIFIED,
                evidence="pytest passed 1/1",
                source="sandbox:pytest",
            )
        ],
        disagreements=[],
        untested_areas=["Số thực (float) hoặc giá trị None"],
        execution_result=ExecutionResult(
            passed=True,
            exit_code=0,
            stdout="1 passed in 0.02s",
            duration_ms=20.0,
            untested_areas=["float inputs"],
        ),
        verification_summary="Đã chạy thử hàm trong sandbox và không phát hiện bất đồng.",
        usage=[
            UsageMetrics(
                model="qwen2.5:3b",
                prompt_tokens=120,
                completion_tokens=45,
                latency_ms=850.0,
                estimated_cost_usd=0.0,
            )
        ],
    )
    assert resp.confidence == ConfidenceLevel.VERIFIED
    assert resp.execution_result is not None
    assert resp.execution_result.passed is True
    assert len(resp.claims) == 1


def test_verified_response_rejects_invalid_confidence_score() -> None:
    """confidence_score outside [0.0, 1.0] must raise ValidationError."""
    with pytest.raises(ValidationError):
        VerifiedResponse(
            answer="Test",
            confidence=ConfidenceLevel.UNVERIFIED,
            confidence_score=1.5,
        )

    with pytest.raises(ValidationError):
        VerifiedResponse(
            answer="Test",
            confidence=ConfidenceLevel.UNVERIFIED,
            confidence_score=-0.1,
        )
