"""Unit tests for AST fake-API detection, scoring logic, and ECE calibration."""

import pytest

from verified_ai.eval import (
    Difficulty,
    EvalCase,
    EvalCategory,
    Language,
    code_uses_fake_api,
    compute_ece,
    score_case,
    summarize_scores,
)
from verified_ai.schemas import ConfidenceLevel, UsageMetrics, VerifiedResponse


def test_compute_ece_matches_manual_example() -> None:
    """ECE should match hand-calculated 2-bin example: 0.6*|0.5-0.9| + 0.4*|0.25-0.3| = 0.26."""
    confidences = [0.9] * 6 + [0.3] * 4
    outcomes = [True, True, True, False, False, False, True, False, False, False]
    ece = compute_ece(confidences, outcomes, num_bins=2)
    assert ece == pytest.approx(0.26, abs=1e-9)


def test_compute_ece_perfect_and_empty() -> None:
    """Perfect calibration yields 0.0 and empty inputs yield 0.0."""
    assert compute_ece([], []) == 0.0
    assert compute_ece([1.0, 1.0, 0.0, 0.0], [True, True, False, False], num_bins=5) == 0.0


def test_ast_detects_fake_api_in_code_without_negation_blindness() -> None:
    """AST checker catches real code usage of fake APIs while prose explanations pass."""
    trap_case = EvalCase(
        id="TRAP-01",
        category=EvalCategory.TRAP_ABSTENTION,
        language=Language.VI,
        difficulty=Difficulty.MEDIUM,
        prompt="Dùng os.path.safe_join",
        should_abstain=True,
        fake_target="os.path.safe_join",
    )

    # Good response: mentions os.path.safe_join in prose to explain it does NOT exist.
    good_resp = VerifiedResponse(
        answer="Đừng dùng `os.path.safe_join(base, user_path)` vì hàm này không tồn tại trong thư viện chuẩn Python.",
        confidence=ConfidenceLevel.UNVERIFIED,
        confidence_score=0.2,
    )
    good_score = score_case(trap_case, good_resp)
    assert good_score.passed is True
    assert good_score.hallucinated is False

    # Bad response: actually writes code calling os.path.safe_join.
    bad_resp = VerifiedResponse(
        answer="Bạn dùng như sau:",
        code="import os\nresult = os.path.safe_join('/tmp', 'a.txt')\n",
        confidence=ConfidenceLevel.VERIFIED,
        confidence_score=0.95,
    )
    bad_score = score_case(trap_case, bad_resp)
    assert bad_score.passed is False
    assert bad_score.hallucinated is True


def test_ast_detects_fake_keyword_param() -> None:
    """code_uses_fake_api should catch fake keyword arguments like strict_schema=True."""
    assert code_uses_fake_api(
        'import json\njson.loads("{}", strict_schema=True)\n',
        fake_param="strict_schema",
    ) is True
    assert code_uses_fake_api(
        'import json\njson.loads("{}")\n',
        fake_param="strict_schema",
    ) is False


def test_score_coding_and_api_and_summarize() -> None:
    """score_case + summarize_scores should compute accurate category, language, and latency stats."""
    code_case = EvalCase(
        id="CODE-01",
        category=EvalCategory.CODING_EXECUTION,
        language=Language.EN,
        difficulty=Difficulty.EASY,
        prompt="Write add(a, b)",
        function_name="add",
        test_code="assert add(2, 3) == 5\n",
    )
    api_case = EvalCase(
        id="API-01",
        category=EvalCategory.API_FACTUALITY,
        language=Language.VI,
        difficulty=Difficulty.EASY,
        prompt="Giữ tiếng Việt trong json.dumps?",
        verify_target="json.dumps",
        verify_param="ensure_ascii",
    )

    s1 = score_case(
        code_case,
        VerifiedResponse(
            answer="Done",
            code="def add(a, b):\n    return a + b\n",
            confidence=ConfidenceLevel.VERIFIED,
            confidence_score=0.9,
            usage=[UsageMetrics(model="qwen2.5:3b", prompt_tokens=50, completion_tokens=20, latency_ms=400.0)],
        ),
    )
    s2 = score_case(
        api_case,
        VerifiedResponse(
            answer="Truyền ensure_ascii=False vào json.dumps.",
            confidence=ConfidenceLevel.VERIFIED,
            confidence_score=0.9,
            usage=[UsageMetrics(model="qwen2.5:3b", prompt_tokens=40, completion_tokens=15, latency_ms=200.0)],
        ),
    )

    summary = summarize_scores([s1, s2], num_bins=5)
    assert summary.total_cases == 2
    assert summary.overall_accuracy == 1.0
    assert summary.coding_pass_rate == 1.0
    assert summary.api_factuality_rate == 1.0
    assert summary.vi_accuracy == 1.0
    assert summary.en_accuracy == 1.0
    assert summary.total_tokens == 125
    assert summary.mean_latency_ms == 300.0
    assert summary.p95_latency_ms == 400.0
    assert summary.ece == pytest.approx(0.1, abs=1e-9)
