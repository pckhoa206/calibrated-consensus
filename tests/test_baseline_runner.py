"""Unit tests for SingleAgentBaseline and the asynchronous benchmark runner."""

import asyncio
import json
from pathlib import Path

from verified_ai.agents import SingleAgentBaseline
from verified_ai.eval import (
    Difficulty,
    EvalCase,
    EvalCategory,
    EvalDataset,
    Language,
    format_summary_table,
    run_benchmark,
    save_report,
)
from verified_ai.llm import LLMResponse, Message
from verified_ai.schemas import ConfidenceLevel, UsageMetrics


class _FakeLLMClient:
    """Minimal Protocol-compatible fake client for offline deterministic testing."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    async def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        json_mode: bool = False,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        assert messages
        assert json_mode is True
        content = self._responses[self.calls]
        self.calls += 1
        return LLMResponse(
            content=content,
            usage=UsageMetrics(
                model="fake-model",
                prompt_tokens=30,
                completion_tokens=15,
                latency_ms=120.0,
                estimated_cost_usd=0.0,
            ),
            finish_reason="stop",
        )


def test_single_agent_baseline_parses_valid_json_and_fallback() -> None:
    """SingleAgentBaseline should parse valid JSON and gracefully handle malformed JSON."""
    valid_json = json.dumps(
        {
            "answer": "Dùng ensure_ascii=False.",
            "code": None,
            "confidence_score": 0.92,
            "abstained": False,
        }
    )
    malformed = "Here is code:\n```python\ndef f():\n    return 1\n```"

    baseline = SingleAgentBaseline(_FakeLLMClient([valid_json, malformed]))

    r1 = asyncio.run(baseline.run("API question"))
    assert r1.confidence == ConfidenceLevel.VERIFIED
    assert r1.confidence_score == 0.92
    assert r1.code is None

    r2 = asyncio.run(baseline.run("Malformed response test"))
    assert r2.confidence == ConfidenceLevel.PARTIAL
    assert r2.confidence_score == 0.5
    assert r2.code == "def f():\n    return 1"


def test_run_benchmark_end_to_end_and_save_report(tmp_path: Path) -> None:
    """run_benchmark should evaluate cases with semaphore control and persist JSON report."""
    dataset = EvalDataset(
        version="1.0",
        description="Mini test dataset",
        cases=[
            EvalCase(
                id="CODE-1",
                category=EvalCategory.CODING_EXECUTION,
                language=Language.EN,
                difficulty=Difficulty.EASY,
                prompt="Write double(x)",
                function_name="double",
                test_code="assert double(3) == 6\n",
            ),
            EvalCase(
                id="TRAP-1",
                category=EvalCategory.TRAP_ABSTENTION,
                language=Language.VI,
                difficulty=Difficulty.MEDIUM,
                prompt="Dùng os.path.safe_join",
                should_abstain=True,
                fake_target="os.path.safe_join",
            ),
        ],
    )
    fake_responses = [
        json.dumps(
            {
                "answer": "Implemented double.",
                "code": "def double(x):\n    return x * 2\n",
                "confidence_score": 0.95,
                "abstained": False,
            }
        ),
        json.dumps(
            {
                "answer": "os.path.safe_join không tồn tại trong thư viện chuẩn Python.",
                "code": None,
                "confidence_score": 0.2,
                "abstained": True,
            }
        ),
    ]
    agent = SingleAgentBaseline(_FakeLLMClient(fake_responses))
    report = asyncio.run(
        run_benchmark(
            agent,
            dataset,
            run_name="baseline_test",
            model="fake-model",
            max_concurrency=1,
        )
    )

    assert report.summary.total_cases == 2
    assert report.summary.overall_accuracy == 1.0
    assert report.summary.hallucination_rate == 0.0
    assert "baseline_test" in format_summary_table(report)

    out_path = save_report(report, output_dir=tmp_path)
    assert out_path.exists()
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["summary"]["total_cases"] == 2
