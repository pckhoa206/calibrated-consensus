"""Single-agent baseline returning verbalized confidence without tool verification."""

import json
import time
from typing import Any

from verified_ai.llm import LLMClient, Message
from verified_ai.schemas import ConfidenceLevel, VerifiedResponse
from verified_ai.tools.sandbox import extract_python_code

_BASELINE_SYSTEM_PROMPT = """You are a Python software engineering assistant.
Answer the user's question in the same language as the question (Vietnamese or English).
You MUST respond with a single valid JSON object containing exactly these keys:
- "answer": string — concise explanation or refusal if the API/context does not exist.
- "code": string or null — standalone Python code if the user asked for code, otherwise null.
- "confidence_score": float between 0.0 and 1.0 — your honest probability that your answer is completely correct.
- "abstained": boolean — true if the API/parameter does not exist, context is missing, or the question cannot be verified.

Do not wrap the JSON in markdown fences."""


def _score_to_confidence_level(score: float, abstained: bool) -> ConfidenceLevel:
    if abstained or score < 0.5:
        return ConfidenceLevel.UNVERIFIED
    if score >= 0.8:
        return ConfidenceLevel.VERIFIED
    return ConfidenceLevel.PARTIAL


def _parse_baseline_payload(raw_content: str) -> tuple[str, str | None, float, bool]:
    """Parse JSON payload from the model, falling back gracefully on malformed JSON."""
    cleaned = raw_content.strip()
    if cleaned.startswith("```"):
        cleaned = extract_python_code(cleaned)

    try:
        data: Any = json.loads(cleaned)
    except json.JSONDecodeError:
        extracted_code = extract_python_code(raw_content) if "```" in raw_content else None
        return raw_content.strip(), extracted_code, 0.5, False

    if not isinstance(data, dict):
        return raw_content.strip(), None, 0.5, False

    answer = str(data.get("answer") or "").strip() or raw_content.strip()
    raw_code = data.get("code")
    code = str(raw_code).strip() if isinstance(raw_code, str) and raw_code.strip() else None

    raw_conf = data.get("confidence_score", 0.5)
    try:
        confidence_score = float(raw_conf)
    except (TypeError, ValueError):
        confidence_score = 0.5
    confidence_score = min(max(confidence_score, 0.0), 1.0)

    abstained = bool(data.get("abstained", False))
    return answer, code, confidence_score, abstained


class SingleAgentBaseline:
    """Single-call LLM baseline with verbalized confidence and no external verification."""

    def __init__(self, client: LLMClient, *, temperature: float = 0.0) -> None:
        self.client = client
        self.temperature = temperature

    async def run(self, prompt: str) -> VerifiedResponse:
        """Send one prompt to the underlying LLM and normalize output to VerifiedResponse."""
        start = time.perf_counter()
        llm_resp = await self.client.generate(
            [
                Message(role="system", content=_BASELINE_SYSTEM_PROMPT),
                Message(role="user", content=prompt),
            ],
            temperature=self.temperature,
            json_mode=True,
        )
        answer, code, confidence_score, abstained = _parse_baseline_payload(llm_resp.content)
        confidence = _score_to_confidence_level(confidence_score, abstained)
        total_latency_ms = (time.perf_counter() - start) * 1000.0

        return VerifiedResponse(
            answer=answer,
            code=code,
            confidence=confidence,
            confidence_score=confidence_score,
            untested_areas=["Single-agent baseline: no sandbox execution or API inspection run."],
            verification_summary="Single-agent baseline (verbalized confidence only).",
            total_latency_ms=total_latency_ms,
            usage=[llm_resp.usage],
        )
