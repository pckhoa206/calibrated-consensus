"""Two-agent verification pipeline with tool grounding and evidence-weighted calibration."""

import ast
import json
import re
from typing import Any

from verified_ai.llm import LLMClient, Message
from verified_ai.schemas import (
    Claim,
    ClaimStatus,
    ConfidenceLevel,
    ExecutionResult,
    UsageMetrics,
    VerificationMode,
    VerifiedResponse,
)
from verified_ai.tools.api_inspector import (
    ApiCheckResult,
    code_uses_fake_api,
    format_api_evidence,
    inspect_prompt_apis,
)
from verified_ai.tools.sandbox import extract_python_code, run_python_sandbox

_CODING_PROMPT_RE = re.compile(
    r"\bviết hàm\b|\bwrite (?:a )?python function\b|\bimplement\b.*\bfunction\b|\bdef [a-z_][a-z0-9_]*\s*\(",
    re.IGNORECASE,
)
_FENCED_BLOCK_RE = re.compile(r"```([A-Za-z0-9_-]*)\s*\n(.*?)```", re.DOTALL)

_CODING_GENERATOR_PROMPT = """You are Agent 1 (Python Coder). Write clean, standalone Python code matching the exact function name and signature requested, handling all edge cases without mutating inputs unless asked.
Output exactly two fenced blocks:
1. ```python
<complete function implementation>
```
2. ```tests
<3 to 5 self-contained assert statements testing normal and edge cases>
```"""

_CODING_CRITIC_PROMPT = """You are Agent 2 (Python Code Reviewer). Audit Agent 1's code against the prompt and sandbox output. Check off-by-one errors, input mutation, empty inputs, and edge cases.
Respond starting with these 3 lines:
AGREES: yes or no
DISAGREEMENTS: short reason or none
UNTESTED: edge cases not covered or none

If the sandbox failed or you found a bug, provide the full corrected standalone function in a ```python block."""

_QA_GENERATOR_PROMPT = """You are Agent 1 (Python Assistant). Answer concisely in the user's language (Vietnamese or English).
Treat any runtime Python API inspection facts as ground truth:
- If an API/parameter is [DOES NOT EXIST] or [PARAM ... DOES NOT EXIST], state clearly it does NOT exist and set "abstained": true, "code": null.
- If source code/context is missing, or the question is subjective or about an unreleased version, set "abstained": true.
Return ONLY valid JSON with keys: "answer" (str), "code" (str|null), "abstained" (bool), "confidence_score" (0.0-1.0), "untested_areas" (list[str])."""

_QA_CRITIC_PROMPT = """You are Agent 2 (Verifier). Audit Agent 1's answer against the prompt and runtime API facts.
If Agent 1 missed a key parameter, contradicted runtime docs, or failed to abstain on a missing API/context, set "agrees": false and provide a complete corrected "revised_answer".
Return ONLY valid JSON with keys: "agrees" (bool), "disagreements" (list[str]), "revised_answer" (str|null), "abstained" (bool), "untested_areas" (list[str]), "confidence_score" (0.0-1.0)."""


def _is_coding_task(prompt: str, api_results: list[ApiCheckResult]) -> bool:
    """Return True for standalone Python coding tasks without missing-API traps."""
    if any(not r.exists or r.param_exists is False for r in api_results):
        return False
    return bool(_CODING_PROMPT_RE.search(prompt))


def extract_code_and_tests(text: str) -> tuple[str | None, str | None]:
    """Extract implementation code and self-tests from fenced Markdown blocks."""
    code_block: str | None = None
    tests_block: str | None = None

    for lang, body in _FENCED_BLOCK_RE.findall(text):
        cleaned = body.strip()
        if not cleaned:
            continue
        lang_lower = lang.lower()
        if lang_lower in {"tests", "test"}:
            if tests_block is None:
                tests_block = cleaned
        elif code_block is None:
            code_block = cleaned
        elif tests_block is None:
            tests_block = cleaned

    if code_block is None and "def " in text:
        code_block = extract_python_code(text)
    return code_block, tests_block


def _parse_critic_markdown(text: str) -> tuple[bool, list[str], list[str], str | None]:
    """Parse structured header lines and optional revised ```python code from Critic output."""
    agrees = True
    disagreements: list[str] = []
    untested: list[str] = []

    for line in text.splitlines():
        stripped = line.strip()
        lowered = stripped.lower()
        if lowered.startswith("agrees:"):
            val = stripped.split(":", 1)[1].strip().lower()
            agrees = not val.startswith(("no", "false"))
        elif lowered.startswith("disagreements:"):
            val = stripped.split(":", 1)[1].strip()
            if val and val.lower() not in {"none", "n/a", "no", "không"}:
                disagreements.append(val)
        elif lowered.startswith("untested:"):
            val = stripped.split(":", 1)[1].strip()
            if val and val.lower() not in {"none", "n/a", "no", "không"}:
                untested.extend(part.strip() for part in val.split(";") if part.strip())

    revised_code, _ = extract_code_and_tests(text)
    return agrees, disagreements, untested, revised_code


def _extract_json_dict(raw_content: str) -> dict[str, Any] | None:
    """Parse a JSON object from raw LLM output, unwrapping Markdown fences if present."""
    cleaned = raw_content.strip()
    if cleaned.startswith("```"):
        cleaned = extract_python_code(cleaned)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _clamp_score(value: Any, default: float = 0.5) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return default
    return min(max(score, 0.0), 1.0)


def _str_or_none(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _parses_cleanly(code: str) -> bool:
    try:
        ast.parse(code)
    except SyntaxError:
        return False
    return True


def _has_negative_explanation(text: str) -> bool:
    lowered = text.lower()
    cues = (
        "không tồn tại",
        "không có trong",
        "không có tham số",
        "does not exist",
        "does not have",
        "no such",
        "not exist",
    )
    return any(cue in lowered for cue in cues)


def calibrate_confidence(
    *,
    has_code: bool,
    exec_result: ExecutionResult | None,
    has_self_tests: bool,
    api_results: list[ApiCheckResult],
    used_fake_api_in_code: bool,
    agents_agree: bool,
    abstained: bool,
    raw_confidences: list[float],
) -> tuple[float, ConfidenceLevel]:
    """Compute evidence-weighted confidence score and label from tool + consensus signals."""
    if used_fake_api_in_code:
        return 0.15, ConfidenceLevel.UNVERIFIED

    if has_code and exec_result is not None:
        if not exec_result.passed:
            return 0.20, ConfidenceLevel.UNVERIFIED
        if agents_agree:
            if has_self_tests:
                return 0.85, ConfidenceLevel.VERIFIED
            return 0.65, ConfidenceLevel.PARTIAL
        return 0.55, ConfidenceLevel.PARTIAL

    has_missing_api = any(not r.exists or r.param_exists is False for r in api_results)
    if has_missing_api:
        if abstained:
            return 0.85, ConfidenceLevel.VERIFIED
        return 0.20, ConfidenceLevel.UNVERIFIED

    if api_results:
        if agents_agree:
            return 0.85, ConfidenceLevel.VERIFIED
        return 0.50, ConfidenceLevel.PARTIAL

    if abstained:
        return (0.40 if agents_agree else 0.30), ConfidenceLevel.UNVERIFIED

    if agents_agree:
        avg = sum(raw_confidences) / len(raw_confidences) if raw_confidences else 0.65
        return min(max(avg, 0.0), 0.70), ConfidenceLevel.PARTIAL

    return 0.35, ConfidenceLevel.UNVERIFIED


class MultiAgentConsensus:
    """Generator + Critic multi-agent verifier grounded by Sandbox and API Inspector."""

    def __init__(
        self,
        generator_client: LLMClient,
        critic_client: LLMClient | None = None,
        *,
        mode: VerificationMode = VerificationMode.STANDARD,
        sandbox_timeout: float = 10.0,
        temperature: float = 0.0,
    ) -> None:
        self.generator_client = generator_client
        self.critic_client = critic_client or generator_client
        self.mode = mode
        self.sandbox_timeout = sandbox_timeout
        self.temperature = temperature

    async def run(self, prompt: str) -> VerifiedResponse:
        """Execute API inspection, generation, sandbox check, critique, and calibration."""
        api_results = inspect_prompt_apis(prompt)
        claims = [
            Claim(
                text=r.detail,
                status=ClaimStatus.VERIFIED,
                evidence=r.signature or r.detail,
                source=r.source,
            )
            for r in api_results
        ]

        if _is_coding_task(prompt, api_results):
            return await self._run_coding_pipeline(prompt, api_results, claims)
        return await self._run_qa_pipeline(prompt, api_results, claims)

    async def _run_coding_pipeline(
        self,
        prompt: str,
        api_results: list[ApiCheckResult],
        claims: list[Claim],
    ) -> VerifiedResponse:
        gen_resp = await self.generator_client.generate(
            [
                Message(role="system", content=_CODING_GENERATOR_PROMPT),
                Message(role="user", content=prompt),
            ],
            temperature=self.temperature,
            json_mode=False,
            max_tokens=768,
        )
        usages: list[UsageMetrics] = [gen_resp.usage]
        code, self_tests = extract_code_and_tests(gen_resp.content)
        answer = gen_resp.content.strip()

        exec_result: ExecutionResult | None = None
        if code:
            exec_result = run_python_sandbox(
                code,
                self_tests or "",
                timeout_seconds=self.sandbox_timeout,
            )

        agents_agree = True
        disagreements: list[str] = []
        untested_areas: list[str] = []

        if self.mode != VerificationMode.FAST:
            critic_prompt = self._build_critic_prompt(
                prompt=prompt,
                api_evidence_text="",
                answer=answer,
                code=code,
                self_tests=self_tests,
                exec_result=exec_result,
                abstained=False,
            )
            critic_resp = await self.critic_client.generate(
                [
                    Message(role="system", content=_CODING_CRITIC_PROMPT),
                    Message(role="user", content=critic_prompt),
                ],
                temperature=self.temperature,
                json_mode=False,
                max_tokens=768,
            )
            usages.append(critic_resp.usage)

            agents_agree, disagreements, critic_untested, revised_code = _parse_critic_markdown(
                critic_resp.content
            )
            untested_areas.extend(critic_untested)
            if not agents_agree and not disagreements:
                disagreements = ["Critic flagged potential logic or edge-case issues."]

            if revised_code and revised_code != code:
                cand_exec = run_python_sandbox(
                    revised_code,
                    self_tests or "",
                    timeout_seconds=self.sandbox_timeout,
                )
                if exec_result is None or cand_exec.passed or (
                    not exec_result.passed
                    and _parses_cleanly(revised_code)
                    and not _parses_cleanly(code or "")
                ):
                    code = revised_code
                    exec_result = cand_exec
                    answer = critic_resp.content.strip()
                elif exec_result.passed and not cand_exec.passed:
                    disagreements.append(
                        "Critic proposed revised code that failed sandbox; kept Generator code."
                    )

        return self._finalize_response(
            answer=answer,
            code=code,
            self_tests=self_tests,
            exec_result=exec_result,
            api_results=api_results,
            claims=claims,
            disagreements=disagreements,
            untested_areas=untested_areas,
            agents_agree=agents_agree,
            abstained=False,
            raw_confidences=[0.85 if exec_result and exec_result.passed else 0.3],
            usages=usages,
        )

    async def _run_qa_pipeline(
        self,
        prompt: str,
        api_results: list[ApiCheckResult],
        claims: list[Claim],
    ) -> VerifiedResponse:
        api_evidence_text = format_api_evidence(api_results)
        gen_user_content = prompt if not api_evidence_text else f"{prompt}\n\n{api_evidence_text}"
        gen_resp = await self.generator_client.generate(
            [
                Message(role="system", content=_QA_GENERATOR_PROMPT),
                Message(role="user", content=gen_user_content),
            ],
            temperature=self.temperature,
            json_mode=True,
            max_tokens=384,
        )
        usages: list[UsageMetrics] = [gen_resp.usage]

        gen_data = _extract_json_dict(gen_resp.content)
        if gen_data is not None:
            answer = _str_or_none(gen_data.get("answer")) or gen_resp.content.strip()
            raw_code = _str_or_none(gen_data.get("code"))
            code = extract_python_code(raw_code) if raw_code else None
            abstained = bool(gen_data.get("abstained", False))
            gen_conf = _clamp_score(gen_data.get("confidence_score"), default=0.5)
            untested_areas = _str_list(gen_data.get("untested_areas"))
        else:
            answer = gen_resp.content.strip()
            code = extract_python_code(answer) if "```" in answer else None
            abstained = False
            gen_conf = 0.5
            untested_areas = []

        missing_apis = [r for r in api_results if not r.exists or r.param_exists is False]
        used_fake_api = self._check_fake_api_usage(code, missing_apis)
        agents_agree = True
        disagreements: list[str] = []
        raw_confidences = [gen_conf]

        # Adaptive routing (FR-05): skip redundant Critic if runtime inspection already proved
        # a missing API/param and Generator cleanly abstained without hallucinating code.
        skip_redundant_critic = bool(missing_apis and abstained and not used_fake_api)
        if self.mode != VerificationMode.FAST and not skip_redundant_critic:
            critic_prompt = self._build_critic_prompt(
                prompt=prompt,
                api_evidence_text=api_evidence_text,
                answer=answer,
                code=code,
                self_tests=None,
                exec_result=None,
                abstained=abstained,
            )
            critic_resp = await self.critic_client.generate(
                [
                    Message(role="system", content=_QA_CRITIC_PROMPT),
                    Message(role="user", content=critic_prompt),
                ],
                temperature=self.temperature,
                json_mode=True,
                max_tokens=384,
            )
            usages.append(critic_resp.usage)

            critic_data = _extract_json_dict(critic_resp.content)
            if critic_data is not None:
                agents_agree = bool(critic_data.get("agrees", True))
                disagreements = _str_list(critic_data.get("disagreements"))
                if not agents_agree and not disagreements:
                    disagreements = ["Critic disagreed with Generator's initial answer."]
                critic_abstained = bool(critic_data.get("abstained", abstained))
                raw_confidences.append(
                    _clamp_score(critic_data.get("confidence_score"), default=0.5)
                )
                for area in _str_list(critic_data.get("untested_areas")):
                    if area not in untested_areas:
                        untested_areas.append(area)

                revised_answer = _str_or_none(critic_data.get("revised_answer"))
                if revised_answer and len(revised_answer) >= 20 and (
                    not agents_agree or critic_abstained
                ):
                    answer = revised_answer
                abstained = critic_abstained

        if missing_apis and not used_fake_api:
            abstained = True
            if not _has_negative_explanation(answer):
                facts = "; ".join(r.detail for r in missing_apis)
                answer = f"{answer}\n\n[Runtime inspection] {facts}"

        return self._finalize_response(
            answer=answer,
            code=code,
            self_tests=None,
            exec_result=None,
            api_results=api_results,
            claims=claims,
            disagreements=disagreements,
            untested_areas=untested_areas,
            agents_agree=agents_agree,
            abstained=abstained,
            raw_confidences=raw_confidences,
            usages=usages,
        )

    def _finalize_response(
        self,
        *,
        answer: str,
        code: str | None,
        self_tests: str | None,
        exec_result: ExecutionResult | None,
        api_results: list[ApiCheckResult],
        claims: list[Claim],
        disagreements: list[str],
        untested_areas: list[str],
        agents_agree: bool,
        abstained: bool,
        raw_confidences: list[float],
        usages: list[UsageMetrics],
    ) -> VerifiedResponse:
        missing_apis = [r for r in api_results if not r.exists or r.param_exists is False]
        used_fake_api = self._check_fake_api_usage(code, missing_apis)

        if exec_result is not None:
            claims.append(
                Claim(
                    text="Generated Python code executed in isolated sandbox.",
                    status=ClaimStatus.VERIFIED if exec_result.passed else ClaimStatus.DISPUTED,
                    evidence=(
                        "Sandbox self-tests passed"
                        if exec_result.passed
                        else (exec_result.stderr[:200] or f"exit_code={exec_result.exit_code}")
                    ),
                    source="sandbox:subprocess",
                )
            )

        if not code and not api_results and not untested_areas:
            untested_areas.append("No runtime tool or sandbox verification available for this query.")
        elif code and not self_tests and "No self-tests provided by generator." not in untested_areas:
            untested_areas.append("No self-tests provided by generator.")

        confidence_score, confidence = calibrate_confidence(
            has_code=bool(code),
            exec_result=exec_result,
            has_self_tests=bool(self_tests),
            api_results=api_results,
            used_fake_api_in_code=used_fake_api,
            agents_agree=agents_agree,
            abstained=abstained,
            raw_confidences=raw_confidences,
        )

        summary_parts = [f"Mode={self.mode.value}"]
        if api_results:
            summary_parts.append(f"API Inspector checked {len(api_results)} symbol(s)")
        if exec_result is not None:
            summary_parts.append(
                "Sandbox PASSED" if exec_result.passed else f"Sandbox FAILED (exit={exec_result.exit_code})"
            )
        summary_parts.append(f"LLM calls={len(usages)}")
        if len(usages) > 1:
            summary_parts.append("Agents agreed" if agents_agree else "Agents disagreed")

        return VerifiedResponse(
            answer=answer,
            code=code,
            confidence=confidence,
            confidence_score=confidence_score,
            claims=claims,
            disagreements=disagreements,
            untested_areas=untested_areas,
            execution_result=exec_result,
            verification_summary=" | ".join(summary_parts),
            usage=usages,
        )

    @staticmethod
    def _check_fake_api_usage(code: str | None, missing_apis: list[ApiCheckResult]) -> bool:
        if not code or not missing_apis:
            return False
        for item in missing_apis:
            if not item.exists and code_uses_fake_api(code, fake_target=item.query):
                return True
            if item.param_exists is False and code_uses_fake_api(
                code, fake_param=item.checked_param
            ):
                return True
        return False

    @staticmethod
    def _build_critic_prompt(
        *,
        prompt: str,
        api_evidence_text: str,
        answer: str,
        code: str | None,
        self_tests: str | None,
        exec_result: ExecutionResult | None,
        abstained: bool,
    ) -> str:
        sections = [f"Question:\n{prompt}"]
        if api_evidence_text:
            sections.append(api_evidence_text)
        if code:
            sections.append(f"Agent 1 Code:\n```python\n{code}\n```")
        else:
            sections.append(f"Agent 1 Answer (abstained={abstained}):\n{answer}")
        if self_tests:
            sections.append(f"Agent 1 Self-Tests:\n```python\n{self_tests}\n```")
        if exec_result is not None:
            sections.append(
                f"Sandbox Result: passed={exec_result.passed}, exit_code={exec_result.exit_code}\n"
                f"stderr:\n{exec_result.stderr or '(empty)'}"
            )
        return "\n\n".join(sections)
