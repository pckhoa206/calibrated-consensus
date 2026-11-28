"""Unit and integration tests for the deterministic AST Repo Scout and VerifiedRepoScout."""

import asyncio
import json
from pathlib import Path

import httpx

from verified_ai.agents.scout_agent import VerifiedRepoScout
from verified_ai.llm import LLMResponse, Message
from verified_ai.schemas import ConfidenceLevel, UsageMetrics
from verified_ai.tools.repo_scout import (
    build_llm_context,
    format_scout_report_markdown,
    scout_repository,
)


def _create_sample_repo(root: Path) -> Path:
    (root / "src").mkdir(parents=True, exist_ok=True)
    (root / ".venv" / "lib").mkdir(parents=True, exist_ok=True)
    (root / "__pycache__").mkdir(parents=True, exist_ok=True)
    (root / "web").mkdir(parents=True, exist_ok=True)

    (root / "src" / "pricing.py").write_text(
        '"""Pricing and tax calculation helpers."""\n\n'
        "def compute_invoice_total(subtotal: float, tax_rate: float = 0.1) -> float:\n"
        '    """Compute final invoice total including VAT tax."""\n'
        "    if subtotal < 0:\n"
        '        raise ValueError("negative subtotal")\n'
        "    return round(subtotal * (1.0 + tax_rate), 2)\n",
        encoding="utf-8",
    )
    (root / "src" / "checkout.py").write_text(
        "from src.pricing import compute_invoice_total\n\n"
        "def finalize_order(subtotal: float) -> dict[str, float]:\n"
        "    total = compute_invoice_total(subtotal, tax_rate=0.08)\n"
        '    return {"total": total}\n',
        encoding="utf-8",
    )
    (root / "web" / "cart.html").write_text(
        "<div>\n"
        "  <button data-action='compute_invoice_total'>Checkout</button>\n"
        "</div>\n",
        encoding="utf-8",
    )
    # Ignored directory and binary file should never pollute results
    (root / ".venv" / "lib" / "ignored.py").write_text(
        "def compute_invoice_total():\n    return 0\n",
        encoding="utf-8",
    )
    (root / "src" / "blob.py").write_bytes(b"\x00\x01binary_garbage")
    return root


def test_scout_repository_ast_and_callers(tmp_path: Path) -> None:
    """AST scout should rank compute_invoice_total first and list Python + HTML callers."""
    repo = _create_sample_repo(tmp_path)
    report = scout_repository(repo, "compute_invoice_total VAT tax", top_k=5)

    assert report.mode == "ast"
    assert report.confidence == "verified"
    assert report.files_scanned == 3  # pricing.py, checkout.py, cart.html (ignored .venv & blob)
    assert report.targets

    top = report.targets[0]
    assert top.symbol.file == "src/pricing.py"
    assert top.symbol.qualname == "compute_invoice_total"
    assert top.symbol.start_line == 3
    assert "tax_rate: float = 0.1" in top.symbol.signature

    caller_files = {c.file for c in top.callers}
    assert "src/checkout.py" in caller_files
    assert "web/cart.html" in caller_files
    assert all(".venv" not in c.file for c in top.callers)

    ctx = build_llm_context(report, max_chars=2500)
    assert "src/pricing.py:compute_invoice_total" in ctx
    md = format_scout_report_markdown(report)
    assert "src/pricing.py#L3-L7" in md


class _FakeAgreeScoutClient:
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
        del temperature, json_mode, max_tokens
        system = messages[0].content
        if "keywords" in system:
            content = json.dumps({"keywords": ["compute_invoice_total", "tax_rate"]})
        elif "localization verifier" in system:
            content = json.dumps(
                {
                    "selected_targets": ["src/pricing.py:compute_invoice_total"],
                    "summary": "Tax logic lives in compute_invoice_total.",
                    "untested_areas": [],
                }
            )
        else:
            content = json.dumps(
                {
                    "answer": "Hàm `compute_invoice_total` tại `src/pricing.py:L3-L7` tính thuế.",
                    "code": None,
                    "abstained": False,
                    "confidence_score": 0.9,
                    "untested_areas": [],
                }
            )
        return LLMResponse(
            content=content,
            usage=UsageMetrics(model=self.model_name, prompt_tokens=20, completion_tokens=15),
        )


class _FakeDisagreeScoutClient:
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
        del temperature, json_mode, max_tokens
        system = messages[0].content
        if "keywords" in system:
            content = json.dumps({"keywords": ["compute_invoice_total", "finalize_order"]})
        else:
            pick = (
                "src/pricing.py:compute_invoice_total"
                if "qwen" in self.model_name
                else "src/checkout.py:finalize_order"
            )
            content = json.dumps(
                {
                    "selected_targets": [pick],
                    "summary": f"{self.model_name} selected {pick}.",
                    "untested_areas": ["Discount edge case unchecked"],
                }
            )
        return LLMResponse(
            content=content,
            usage=UsageMetrics(model=self.model_name, prompt_tokens=20, completion_tokens=15),
        )


class _OfflineLLMClient:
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
        raise httpx.ConnectError("Connection refused: Ollama not running")


def test_verified_repo_scout_agree_disagree_and_fallback(tmp_path: Path) -> None:
    """Verified mode should handle agreement, union disagreements, and offline AST fallback."""
    repo = _create_sample_repo(tmp_path)

    async def _run() -> None:
        agree_scout = VerifiedRepoScout(
            client_factory=_FakeAgreeScoutClient,
            model="qwen2.5:3b",
            critic_model="gemma3:4b",
            remote_api_url="",
        )
        rep_agree = await agree_scout.locate(repo, "chỗ tính thuế VAT", mode="verified")
        assert rep_agree.mode == "verified"
        assert rep_agree.confidence == "verified"
        assert not rep_agree.disagreements
        assert "2-model consensus" in rep_agree.targets[0].match_reasons

        disagree_scout = VerifiedRepoScout(
            client_factory=_FakeDisagreeScoutClient,
            model="qwen2.5:3b",
            critic_model="gemma3:4b",
            remote_api_url="",
        )
        rep_dis = await disagree_scout.locate(
            repo, "calculate order total", mode="verified"
        )
        assert rep_dis.mode == "verified"
        assert rep_dis.confidence == "partial"
        assert rep_dis.disagreements
        qualnames = {t.symbol.qualname for t in rep_dis.targets}
        assert {"compute_invoice_total", "finalize_order"} <= qualnames

        offline_scout = VerifiedRepoScout(
            client_factory=_OfflineLLMClient,
            model="qwen2.5:3b",
            critic_model="gemma3:4b",
            remote_api_url="",
        )
        rep_fb = await offline_scout.locate(
            repo, "compute_invoice_total", mode="verified"
        )
        assert rep_fb.mode == "ast_fallback"
        assert rep_fb.confidence == "partial"
        assert rep_fb.targets[0].symbol.qualname == "compute_invoice_total"
        assert any("LLM backend offline" in note for note in rep_fb.untested_areas)

    asyncio.run(_run())


def test_verified_repo_scout_ask_project_and_offline(tmp_path: Path) -> None:
    """ask_project should cite repo sources and degrade gracefully when LLM is offline."""
    repo = _create_sample_repo(tmp_path)

    async def _run() -> None:
        scout = VerifiedRepoScout(
            client_factory=_FakeAgreeScoutClient,
            model="qwen2.5:3b",
            critic_model="gemma3:4b",
            remote_api_url="",
        )
        resp = await scout.ask_project(repo, "Hàm nào tính thuế hóa đơn?", mode="fast")
        assert "compute_invoice_total" in resp.answer
        assert any(c.source == "repo:src/pricing.py#L3-L7" for c in resp.claims)

        offline = VerifiedRepoScout(
            client_factory=_OfflineLLMClient,
            model="qwen2.5:3b",
            critic_model="gemma3:4b",
            remote_api_url="",
        )
        fb_resp = await offline.ask_project(repo, "compute_invoice_total", mode="fast")
        assert fb_resp.confidence == ConfidenceLevel.UNVERIFIED
        assert "LLM backend offline" in fb_resp.answer
        assert any(c.source == "repo:src/pricing.py#L3-L7" for c in fb_resp.claims)

    asyncio.run(_run())
