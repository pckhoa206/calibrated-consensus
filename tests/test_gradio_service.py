"""Offline unit tests for verified_ai.gradio_service."""

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx

from verified_ai.gradio_service import (
    format_steps_html,
    format_verdict_html,
    format_verified_response,
    run_compare_pair,
    stream_verified_run,
    stream_verified_studio,
)
from verified_ai.llm import LLMResponse, Message
from verified_ai.schemas import (
    ConfidenceLevel,
    ExecutionResult,
    UsageMetrics,
    VerifiedResponse,
)


class _FakeHFTok:
    pad_token_id = 0
    eos_token_id = 2

    def __init__(self) -> None:
        self.last_prompt = ""

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        del tokenize, add_generation_prompt
        return "\n".join(m["content"] for m in messages)

    def __call__(self, prompt: str, *, return_tensors: str = "pt") -> dict[str, Any]:
        del return_tensors
        self.last_prompt = prompt
        return {"input_ids": [[1, 2]]}

    def decode(self, _ids: list[int], *, skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        if "Critic" in self.last_prompt:
            return "Agrees: yes\nLooks clean."
        return (
            "```python\n"
            "def add(a: int, b: int) -> int:\n"
            "    return a + b\n"
            "```\n\n"
            "```tests\n"
            "assert add(2, 3) == 5\n"
            "```"
        )


class _FakeHFModel:
    def generate(self, **kwargs: Any) -> list[list[int]]:
        return [list(kwargs["input_ids"][0]) + [7, 8, 9]]


class _FakeCloudClient:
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
        del temperature, max_tokens
        if json_mode:
            content = json.dumps(
                {
                    "answer": f"[{self.model_name}] OK",
                    "code": "def mul(a: int, b: int) -> int:\n    return a * b",
                    "abstained": False,
                    "confidence_score": 0.9,
                    "untested_areas": [],
                }
            )
        else:
            content = (
                "```python\n"
                "def mul(a: int, b: int) -> int:\n"
                "    return a * b\n"
                "```\n\n"
                "```tests\n"
                "assert mul(2, 4) == 8\n"
                "```"
            )
        return LLMResponse(
            content=content,
            usage=UsageMetrics(model=self.model_name, prompt_tokens=10, completion_tokens=10),
        )


def test_stream_verified_run_hf_local_yields_steps_and_verified_code() -> None:
    """stream_verified_run should yield live step progress and pass sandbox in hf_local mode."""
    tok = _FakeHFTok()
    mdl = _FakeHFModel()

    async def _run() -> list[tuple[str, str, str, str]]:
        frames: list[tuple[str, str, str, str]] = []
        async for frame in stream_verified_run(
            prompt="Write a Python function `add(a, b)`",
            mode="standard",
            provider="hf_local",
            model="Qwen/Qwen2.5-Coder-0.5B-Instruct",
            hf_loader=lambda _m: (tok, mdl),
        ):
            frames.append(frame)
        return frames

    frames = asyncio.run(_run())
    assert len(frames) >= 2
    final_steps, final_ans, final_code, final_ev = frames[-1]
    assert "Sandbox" in final_steps
    assert "VERIFIED" in final_ans
    assert "def add(" in final_code
    assert "PASS" in final_ev


def test_run_compare_pair_returns_side_by_side_and_summary() -> None:
    """run_compare_pair should compare baseline and consensus cleanly via BYOK factory."""
    seen: list[tuple[str, str, str, str]] = []

    def _cloud_factory(provider: str, model: str, key: str, base_url: str) -> _FakeCloudClient:
        seen.append((provider, model, key, base_url))
        return _FakeCloudClient(model)

    base_md, ver_md, summary_md = asyncio.run(
        run_compare_pair(
            prompt="Write a Python function `mul(a, b)`",
            verification_mode="deep",
            provider="groq",
            model="llama-3.1-8b-instant",
            critic_model="qwen/qwen3-32b",
            api_key="gsk-test-secret",
            cloud_client_factory=_cloud_factory,
        )
    )
    assert "def mul(" in base_md
    assert "VERIFIED" in ver_md
    assert "Bảng đối chiếu nhanh" in summary_md
    assert seen == [
        ("groq", "llama-3.1-8b-instant", "gsk-test-secret", "https://api.groq.com/openai/v1"),
        ("groq", "llama-3.1-8b-instant", "gsk-test-secret", "https://api.groq.com/openai/v1"),
        ("groq", "qwen/qwen3-32b", "gsk-test-secret", "https://api.groq.com/openai/v1"),
    ]


def test_gradio_service_validation_and_secret_scrubbing() -> None:
    """Missing keys, SSRF metadata URLs, 401 errors, and crashes must never leak secrets."""
    # 1. Missing API key
    frames_no_key = asyncio.run(
        _collect_stream(
            prompt="Hello",
            provider="openrouter",
            api_key="",
        )
    )
    assert "API Key" in frames_no_key[-1][1]

    # 2. Metadata SSRF blocked
    frames_ssrf = asyncio.run(
        _collect_stream(
            prompt="Hello",
            provider="openai_compatible",
            api_key="sk-secret",
            api_base_url="http://169.254.169.254/latest/meta-data",
        )
    )
    assert "metadata" in frames_ssrf[-1][1].lower()

    # 3. Upstream 401 redacts API key
    secret = "sk-ultra-secret-999"

    class _UnauthorizedClient:
        async def generate(self, *_a: Any, **_kw: Any) -> LLMResponse:
            req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
            resp = httpx.Response(401, request=req, text=f"Invalid token {secret}")
            raise httpx.HTTPStatusError(f"401 for {secret}", request=req, response=resp)

    frames_401 = asyncio.run(
        _collect_stream(
            prompt="Hello",
            provider="gemini",
            api_key=secret,
            cloud_client_factory=lambda *_a: _UnauthorizedClient(),
        )
    )
    assert "API Key không hợp lệ" in frames_401[-1][1]
    assert secret not in frames_401[-1][1]

    # 4. Unexpected crash emits error_id without raw internal exception
    class _CrashingClient:
        async def generate(self, *_a: Any, **_kw: Any) -> LLMResponse:
            raise RuntimeError("SECRET_DB_URI=postgres://admin:pass@internal")

    frames_500 = asyncio.run(
        _collect_stream(
            prompt="Hello",
            provider="groq",
            api_key=secret,
            cloud_client_factory=lambda *_a: _CrashingClient(),
        )
    )
    assert "mã tham chiếu" in frames_500[-1][1]
    assert "SECRET_DB_URI" not in frames_500[-1][1]
    assert secret not in frames_500[-1][1]


async def _collect_stream(**kwargs: Any) -> list[tuple[str, str, str, str]]:
    out: list[tuple[str, str, str, str]] = []
    async for item in stream_verified_run(**kwargs):
        out.append(item)
    return out


def test_format_steps_html_escapes_untrusted_text_and_streams_pills() -> None:
    """format_steps_html should escape XSS payloads and render horizontal step pills."""
    empty_html = format_steps_html([])
    assert "cc-step-bar" in empty_html

    rendered = format_steps_html(
        [
            {
                "node": "sandbox",
                "label": "<script>alert(1)</script>",
                "status": "done",
                "ms": 42.3,
                "detail": 'bad"attr<tag>',
            },
            {
                "node": "critic",
                "label": "Critic",
                "status": "<img onerror=1>",
                "ms": None,
                "detail": "",
            },
        ]
    )
    assert "<script>" not in rendered
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "bad&quot;attr&lt;tag&gt;" in rendered
    assert "cc-step-done" in rendered
    assert "42ms" in rendered
    assert "cc-step-running" in rendered
    assert "<svg" in rendered
    assert "cc-step-spinner" in rendered
    assert "--i:0" in rendered and "--i:1" in rendered

    tok = _FakeHFTok()
    mdl = _FakeHFModel()
    frames = asyncio.run(
        _collect_stream(
            prompt="Write a Python function `add(a, b)`",
            mode="standard",
            provider="hf_local",
            model="Qwen/Qwen2.5-Coder-1.5B-Instruct",
            hf_loader=lambda _m: (tok, mdl),
            steps_format="html",
        )
    )
    assert frames and 'class="cc-step-bar"' in frames[-1][0]


def test_zerogpu_quota_error_verdict_html_and_code_dedup() -> None:
    """ZeroGPU quota errors, verdict cards, and answer deduplication should work cleanly."""

    class _QuotaClient:
        async def generate(self, *_a: Any, **_kw: Any) -> LLMResponse:
            raise RuntimeError(
                "You have exceeded your ZeroGPU runs limit. Authenticate with a Hugging Face token."
            )

    frames_quota = asyncio.run(
        _collect_stream(
            prompt="Viết đoạn code Python",
            provider="hf_local",
            hf_loader=lambda _m: (_FakeHFTok(), _FakeHFModel()),
            cloud_client_factory=None,
        )
    )
    assert frames_quota

    # Force _QuotaClient directly via BYOK factory hook
    frames_err = asyncio.run(
        _collect_stream(
            prompt="Hello",
            provider="groq",
            api_key="dummy-key",
            cloud_client_factory=lambda *_a: _QuotaClient(),
        )
    )
    assert "Hết lượt ZeroGPU" in frames_err[-1][1]
    assert "Lỗi máy chủ nội bộ" not in frames_err[-1][1]

    sample_resp = VerifiedResponse(
        answer="```python\ndef ok():\n    return 1\n```\n\nHàm trả về 1.",
        code="def ok():\n    return 1",
        confidence=ConfidenceLevel.VERIFIED,
        confidence_score=0.85,
        execution_result=ExecutionResult(passed=True, exit_code=0, duration_ms=18.2),
        total_latency_ms=1250.0,
        usage=[UsageMetrics(model="qwen<xss>", prompt_tokens=5, completion_tokens=5)],
    )
    verdict = format_verdict_html(sample_resp)
    assert "Đã kiểm chứng · 85%" in verdict
    assert "PASS · 18ms" in verdict
    assert "1.25s" in verdict
    assert "<xss>" not in verdict and "&lt;xss&gt;" in verdict

    answer_md, code_str, evidence_md = format_verified_response(sample_resp)
    assert "def ok():" in code_str
    assert "```python" not in answer_md
    assert "Hàm trả về 1." in answer_md
    assert "PASS" in evidence_md

    async def _collect_studio() -> list[tuple[str, str, str, str, str]]:
        tok = _FakeHFTok()
        mdl = _FakeHFModel()
        out: list[tuple[str, str, str, str, str]] = []
        async for item in stream_verified_studio(
            prompt="Viết đoạn code cộng 2 số",
            mode="standard",
            provider="hf_local",
            model="Qwen/Qwen2.5-Coder-1.5B-Instruct",
            hf_loader=lambda _m: (tok, mdl),
        ):
            out.append(item)
        return out

    studio_frames = asyncio.run(_collect_studio())
    assert studio_frames and "cc-verdict-bar" in studio_frames[-1][1]
    assert "PASS" in studio_frames[-1][1]
    # Intermediate streaming frames stay clean without jumping placeholder text
    assert all(frame[2] == "" for frame in studio_frames[:-1])
    # Final Studio answer card does not duplicate the VERIFIED banner already in verdict_html
    assert not studio_frames[-1][2].startswith("### ")
    assert "<svg" in verdict
    assert "cc-meter-fill" in verdict and "--pct:85%" in verdict


def test_app_ui_design_tokens_and_motion_rules() -> None:
    """app.py should apply ui-ux-pro-max typography, reduced-motion, and clickable mode controls."""
    app_src = Path("app.py").read_text(encoding="utf-8")
    assert "IBM Plex Sans" in app_src
    assert "JetBrains Mono" in app_src
    assert "prefers-reduced-motion: reduce" in app_src
    assert "cc-live-dot" in app_src
    assert "cc-mode-radio" in app_src
    assert "mode_dd = gr.Radio(" in app_src
    assert "cmp_mode = gr.Radio(" in app_src
    assert "provider_dd = gr.Radio(" in app_src
    assert "gr.Dropdown(" not in app_src
    assert "transform: none;" in app_src
    assert "button_shadow" not in app_src
