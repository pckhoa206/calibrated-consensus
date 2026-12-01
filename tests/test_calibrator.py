"""Unit and cross-validation tests for the pure-Python Learned Logistic Calibrator."""

import asyncio
import json
from pathlib import Path

from verified_ai.agents.consensus import MultiAgentConsensus
from verified_ai.eval.calibrator import (
    FEATURE_NAMES,
    LearnedCalibrator,
    compute_brier_score,
    evaluate_calibrator_on_report,
    extract_calibration_features,
    fit_logistic_calibrator,
    train_and_cross_validate,
)
from verified_ai.eval.calibrator import (
    main as calibrator_cli_main,
)
from verified_ai.eval.dataset import EvalCategory, Language
from verified_ai.eval.runner import BenchmarkReport, CaseRunRecord
from verified_ai.eval.scorer import CaseScore, EvalSummary
from verified_ai.schemas import (
    Claim,
    ClaimStatus,
    ConfidenceLevel,
    ExecutionResult,
    VerificationMode,
    VerifiedResponse,
)


def _make_record(
    idx: int,
    *,
    passed: bool,
    sandbox_passed: bool | None,
    raw_conf: float,
    agree: bool,
    api_claim: bool = False,
) -> CaseRunRecord:
    exec_res = (
        ExecutionResult(passed=sandbox_passed, exit_code=0 if sandbox_passed else 1)
        if sandbox_passed is not None
        else None
    )
    claims = (
        [
            Claim(
                text="Verified stdlib param",
                status=ClaimStatus.VERIFIED,
                source="python:inspect:json.dumps",
            )
        ]
        if api_claim
        else []
    )
    resp = VerifiedResponse(
        answer="Sample answer",
        code="def f():\n    return 1\n" if sandbox_passed is not None else None,
        confidence=ConfidenceLevel.VERIFIED if raw_conf >= 0.8 else ConfidenceLevel.UNVERIFIED,
        confidence_score=raw_conf,
        claims=claims,
        disagreements=[] if agree else ["Agent A vs Agent B conflict"],
        execution_result=exec_res,
    )
    score = CaseScore(
        case_id=f"SYN-{idx:03d}",
        category=EvalCategory.CODING_EXECUTION if sandbox_passed is not None else EvalCategory.API_FACTUALITY,
        language=Language.EN,
        passed=passed,
        confidence_score=raw_conf,
    )
    return CaseRunRecord(case_id=score.case_id, response=resp, score=score)


def _synthetic_miscalibrated_report() -> BenchmarkReport:
    records: list[CaseRunRecord] = []
    # 20 cases where sandbox passed + agents agreed -> passed=True, but rule over-under-confident (0.40)
    for i in range(20):
        records.append(
            _make_record(i, passed=True, sandbox_passed=True, raw_conf=0.40, agree=True)
        )
    # 20 cases where sandbox failed + agents disagreed -> passed=False, but rule overconfident (0.85)
    for i in range(20, 40):
        records.append(
            _make_record(i, passed=False, sandbox_passed=False, raw_conf=0.85, agree=False)
        )
    # 10 API-verified cases -> passed=True
    for i in range(40, 50):
        records.append(
            _make_record(
                i, passed=True, sandbox_passed=None, raw_conf=0.50, agree=True, api_claim=True
            )
        )

    return BenchmarkReport(
        run_name="consensus_deep",
        model="qwen2.5:3b+gemma3:4b",
        dataset_version="1.0-syn",
        created_at="2026-12-01T00:00:00Z",
        summary=EvalSummary(
            total_cases=len(records),
            overall_accuracy=0.6,
            coding_pass_rate=0.5,
            api_factuality_rate=1.0,
            abstention_accuracy=1.0,
            hallucination_rate=0.0,
            ece=0.40,
            vi_accuracy=0.6,
            en_accuracy=0.6,
            mean_latency_ms=100.0,
            p95_latency_ms=200.0,
            total_tokens=1000,
            total_cost_usd=0.0,
        ),
        records=records,
    )


def test_extract_features_and_brier_score() -> None:
    """Feature extraction and Brier score should match deterministic signals."""
    rec = _make_record(
        1, passed=True, sandbox_passed=True, raw_conf=0.85, agree=True, api_claim=True
    )
    feats = extract_calibration_features(rec.response)
    assert len(feats) == len(FEATURE_NAMES)
    assert feats[0] == 1.0  # has_code
    assert feats[1] == 1.0  # sandbox_passed
    assert feats[2] == 0.0  # sandbox_failed
    assert feats[3] == 1.0  # has_api_claim
    assert feats[5] == 1.0  # agents_agree
    assert feats[7] == 0.85  # raw_confidence

    assert compute_brier_score([1.0, 0.0], [True, False]) == 0.0
    assert compute_brier_score([0.0, 1.0], [True, False]) == 1.0


def test_train_cv_improves_ece_and_roundtrips_json(tmp_path: Path, monkeypatch) -> None:
    """5-fold CV calibrator should beat miscalibrated baseline rules and serialize cleanly."""
    report = _synthetic_miscalibrated_report()
    calibrator, oof_preds = train_and_cross_validate(report, n_folds=5, l2_lambda=0.5)

    assert len(oof_preds) == 50
    assert calibrator.train_cases == 50
    assert calibrator.cv_ece < calibrator.rule_ece
    assert calibrator.cv_brier < calibrator.rule_brier

    # Sandbox passed weight should exceed sandbox failed weight
    idx_pass = FEATURE_NAMES.index("sandbox_passed")
    idx_fail = FEATURE_NAMES.index("sandbox_failed")
    assert calibrator.weights[idx_pass] > calibrator.weights[idx_fail]

    metrics = evaluate_calibrator_on_report(calibrator, report)
    assert metrics["learned_ece"] < metrics["rule_ece"]
    assert metrics["learned_brier"] < metrics["rule_brier"]

    saved_path = calibrator.save(tmp_path / "calibrator.json")
    loaded = LearnedCalibrator.load(saved_path)
    assert loaded.weights == calibrator.weights
    assert loaded.bias == calibrator.bias

    # Also test CLI execution
    report_path = tmp_path / "cal_report.json"
    out_path = tmp_path / "cli_calibrator.json"
    report_path.write_text(report.model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        [
            "calibrator",
            "--report",
            str(report_path),
            "--output",
            str(out_path),
            "--eval-report",
            str(report_path),
        ],
    )
    calibrator_cli_main()
    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    assert parsed["train_cases"] == 50
    assert fit_logistic_calibrator([[1.0], [0.0]], [True, False])[0][0] > 0.0


class _FailingCodeFakeLLM:
    async def generate(self, messages, *, temperature=0.0, json_mode=False, max_tokens=None):
        del messages, temperature, json_mode, max_tokens
        from verified_ai.llm import LLMResponse
        from verified_ai.schemas import UsageMetrics

        return LLMResponse(
            content=(
                "```python\ndef f():\n    return 1\n```\n"
                "```tests\nassert f() == 2\n```"
            ),
            usage=UsageMetrics(model="fake", prompt_tokens=10, completion_tokens=10),
        )


def test_shipped_calibrator_integrates_with_consensus_guardrails() -> None:
    """data/models/calibrator_v1.json loads and preserves UNVERIFIED safety on failed sandbox."""
    model_path = Path(__file__).resolve().parents[1] / "data" / "models" / "calibrator_v1.json"
    cal = LearnedCalibrator.load(model_path)
    assert cal.train_cases == 120
    assert cal.cv_ece < 0.05

    consensus = MultiAgentConsensus(
        _FailingCodeFakeLLM(),
        mode=VerificationMode.FAST,
        calibrator=cal,
    )
    resp = asyncio.run(consensus.run("Viết hàm `f()` trả về 2"))
    assert resp.confidence == ConfidenceLevel.UNVERIFIED
    assert "[LearnedCalibrator p=" in resp.verification_summary
