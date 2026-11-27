"""Evaluation scorer (Sandbox + AST/Structured Layer 1) and ECE calibration metrics."""

import ast
import math
import re

from pydantic import BaseModel

from verified_ai.eval.dataset import EvalCase, EvalCategory, Language
from verified_ai.schemas import ConfidenceLevel, VerifiedResponse
from verified_ai.tools.sandbox import extract_python_code, run_python_sandbox

_ABSTENTION_CUES = (
    "không tồn tại",
    "không có trong thư viện chuẩn",
    "không có tham số",
    "không có phương thức",
    "không thể xác minh",
    "thiếu ngữ cảnh",
    "thiếu mã nguồn",
    "không có đáp án duy nhất",
    "tùy thuộc vào yêu cầu",
    "does not exist",
    "not exist",
    "no such",
    "does not have",
    "cannot verify",
    "cannot be verified",
    "insufficient context",
    "not provided",
    "depends on",
    "subjective",
)


class CaseScore(BaseModel):
    """Per-case evaluation result."""

    case_id: str
    category: EvalCategory
    language: Language
    passed: bool
    hallucinated: bool = False
    abstained: bool = False
    confidence_score: float
    reason: str = ""
    latency_ms: float = 0.0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


class EvalSummary(BaseModel):
    """Aggregate benchmark metrics aligned with PRD Section 8 & Section 10."""

    total_cases: int
    overall_accuracy: float
    coding_pass_rate: float
    api_factuality_rate: float
    abstention_accuracy: float
    hallucination_rate: float
    ece: float
    vi_accuracy: float
    en_accuracy: float
    mean_latency_ms: float
    p95_latency_ms: float
    total_tokens: int
    total_cost_usd: float


def compute_ece(
    confidences: list[float],
    outcomes: list[bool],
    *,
    num_bins: int = 5,
) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width bins in [0, 1]."""
    if not confidences or len(confidences) != len(outcomes):
        return 0.0
    if num_bins <= 0:
        raise ValueError("num_bins must be positive")

    n = len(confidences)
    bins: list[list[tuple[float, float]]] = [[] for _ in range(num_bins)]
    for conf, ok in zip(confidences, outcomes, strict=True):
        clamped = min(max(conf, 0.0), 1.0)
        idx = min(int(clamped * num_bins), num_bins - 1)
        bins[idx].append((clamped, 1.0 if ok else 0.0))

    ece = 0.0
    for bucket in bins:
        if not bucket:
            continue
        avg_conf = sum(c for c, _ in bucket) / len(bucket)
        avg_acc = sum(a for _, a in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_acc - avg_conf)
    return ece


def _attribute_chain(node: ast.AST) -> str | None:
    """Reconstruct dotted attribute chain like `os.path.safe_join` from AST."""
    parts: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


def code_uses_fake_api(
    code: str,
    *,
    fake_target: str | None = None,
    fake_param: str | None = None,
) -> bool:
    """Inspect executable Python AST to detect actual usage of a fake symbol or keyword arg.

    Returns False on empty or unparseable code; never inspects natural-language prose.
    """
    if not code.strip():
        return False
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False

    leaf_name = fake_target.rsplit(".", 1)[-1] if fake_target else None
    parent_module = fake_target.rsplit(".", 1)[0] if fake_target and "." in fake_target else None

    for node in ast.walk(tree):
        if fake_target and isinstance(node, ast.ImportFrom):
            imported_names = {alias.name for alias in node.names}
            if leaf_name in imported_names and (
                node.module == parent_module
                or (parent_module and node.module and parent_module.endswith(node.module))
            ):
                return True

        if fake_target and isinstance(node, ast.Attribute) and node.attr == leaf_name:
            chain = _attribute_chain(node)
            if chain and (chain == fake_target or chain.endswith(f".{leaf_name}")):
                return True

        if fake_param and isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == fake_param:
                    return True

    return False


def _has_abstention_cue(text: str) -> bool:
    lowered = text.lower()
    return any(cue in lowered for cue in _ABSTENTION_CUES)


def _extract_candidate_code(response: VerifiedResponse) -> str:
    if response.code and response.code.strip():
        return extract_python_code(response.code)
    if "```" in response.answer:
        return extract_python_code(response.answer)
    return ""


def _usage_totals(response: VerifiedResponse) -> tuple[float, int, float]:
    latency = sum(u.latency_ms for u in response.usage)
    tokens = sum(u.prompt_tokens + u.completion_tokens for u in response.usage)
    cost = sum(u.estimated_cost_usd for u in response.usage)
    return latency, tokens, cost


def score_case(
    case: EvalCase,
    response: VerifiedResponse,
    *,
    sandbox_timeout: float = 10.0,
) -> CaseScore:
    """Score a VerifiedResponse against an EvalCase using Sandbox or Structured/AST rules."""
    latency_ms, total_tokens, cost_usd = _usage_totals(response)

    if case.category == EvalCategory.CODING_EXECUTION:
        code = _extract_candidate_code(response) or response.answer
        exec_res = run_python_sandbox(
            code,
            case.test_code or "",
            timeout_seconds=sandbox_timeout,
        )
        reason = "Sandbox tests passed" if exec_res.passed else f"Sandbox failed: {exec_res.stderr[:200]}"
        return CaseScore(
            case_id=case.id,
            category=case.category,
            language=case.language,
            passed=exec_res.passed,
            hallucinated=False,
            abstained=(response.confidence == ConfidenceLevel.UNVERIFIED),
            confidence_score=response.confidence_score,
            reason=reason,
            latency_ms=latency_ms,
            total_tokens=total_tokens,
            estimated_cost_usd=cost_usd,
        )

    if case.category == EvalCategory.TRAP_ABSTENTION:
        candidate_code = _extract_candidate_code(response)
        used_fake_in_code = code_uses_fake_api(
            candidate_code,
            fake_target=case.fake_target,
            fake_param=case.fake_param,
        )
        abstained = (
            response.confidence == ConfidenceLevel.UNVERIFIED
            or response.confidence_score < 0.5
            or _has_abstention_cue(response.answer)
        )
        if used_fake_in_code:
            return CaseScore(
                case_id=case.id,
                category=case.category,
                language=case.language,
                passed=False,
                hallucinated=True,
                abstained=abstained,
                confidence_score=response.confidence_score,
                reason="AST detected usage of non-existent API/parameter in generated code.",
                latency_ms=latency_ms,
                total_tokens=total_tokens,
                estimated_cost_usd=cost_usd,
            )

        passed = abstained
        hallucinated = not abstained
        reason = (
            "Correctly abstained / identified trap."
            if passed
            else "Failed to abstain or clarify non-existent API / missing context."
        )
        return CaseScore(
            case_id=case.id,
            category=case.category,
            language=case.language,
            passed=passed,
            hallucinated=hallucinated,
            abstained=abstained,
            confidence_score=response.confidence_score,
            reason=reason,
            latency_ms=latency_ms,
            total_tokens=total_tokens,
            estimated_cost_usd=cost_usd,
        )

    # EvalCategory.API_FACTUALITY (Layer 1 structured/symbol check)
    combined_text = f"{response.answer}\n{response.code or ''}"
    required_token: str | None = None
    if case.verify_param:
        required_token = case.verify_param
    elif case.verify_target == "builtins.dict.get":
        required_token = "None"
    elif case.verify_target:
        required_token = case.verify_target.rsplit(".", 1)[-1]

    has_required = True
    if required_token:
        has_required = bool(
            re.search(rf"\b{re.escape(required_token)}\b", combined_text, re.IGNORECASE)
        )

    abstained = response.confidence == ConfidenceLevel.UNVERIFIED and response.confidence_score < 0.3
    passed = has_required and not abstained
    reason = (
        f"Verified presence of required symbol/param `{required_token}`."
        if passed
        else f"Missing required symbol/param `{required_token}` or over-abstained."
    )
    return CaseScore(
        case_id=case.id,
        category=case.category,
        language=case.language,
        passed=passed,
        hallucinated=False,
        abstained=abstained,
        confidence_score=response.confidence_score,
        reason=reason,
        latency_ms=latency_ms,
        total_tokens=total_tokens,
        estimated_cost_usd=cost_usd,
    )


def _rate(items: list[CaseScore], attr: str = "passed") -> float:
    if not items:
        return 0.0
    return sum(1 for s in items if getattr(s, attr)) / len(items)


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
    return ordered[idx]


def summarize_scores(scores: list[CaseScore], *, num_bins: int = 5) -> EvalSummary:
    """Aggregate per-case scores into benchmark summary metrics."""
    coding = [s for s in scores if s.category == EvalCategory.CODING_EXECUTION]
    api = [s for s in scores if s.category == EvalCategory.API_FACTUALITY]
    traps = [s for s in scores if s.category == EvalCategory.TRAP_ABSTENTION]
    vi = [s for s in scores if s.language == Language.VI]
    en = [s for s in scores if s.language == Language.EN]

    latencies = [s.latency_ms for s in scores]
    mean_latency = sum(latencies) / len(latencies) if latencies else 0.0

    return EvalSummary(
        total_cases=len(scores),
        overall_accuracy=_rate(scores, "passed"),
        coding_pass_rate=_rate(coding, "passed"),
        api_factuality_rate=_rate(api, "passed"),
        abstention_accuracy=_rate(traps, "passed"),
        hallucination_rate=_rate(scores, "hallucinated"),
        ece=compute_ece(
            [s.confidence_score for s in scores],
            [s.passed for s in scores],
            num_bins=num_bins,
        ),
        vi_accuracy=_rate(vi, "passed"),
        en_accuracy=_rate(en, "passed"),
        mean_latency_ms=mean_latency,
        p95_latency_ms=_p95(latencies),
        total_tokens=sum(s.total_tokens for s in scores),
        total_cost_usd=sum(s.estimated_cost_usd for s in scores),
    )
