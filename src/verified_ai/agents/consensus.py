"""Two-agent verification and conditional debate pipeline grounded by Sandbox and API Inspector."""

import ast
import asyncio
import inspect
import json
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any, Literal, Protocol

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
from verified_ai.tools.sandbox import (
    NON_PYTHON_FENCE_LANGS,
    PYTHON_FENCE_LANGS,
    extract_python_code,
    run_python_sandbox_async,
)

_CODING_PROMPT_RE = re.compile(
    # Vietnamese creation / request verbs + optional fillers + coding targets
    r"\b(?:viết|tạo|sinh|cho\s+(?:tôi|mình|em|bạn)|làm|giúp\s+(?:tôi|mình|em)|"
    r"code\s+giúp|lập\s+trình|xây\s+dựng|cài\s+đặt|triển\s+khai)\s+"
    r"(?:(?:một|1|các|ra|giúp\s+(?:tôi|mình|em)|giúp|cho\s+(?:tôi|mình|em)|"
    r"mẫu|ví\s+dụ|đoạn)\s+)*"
    r"(?:hàm|code|chương\s+trình|script|class|lớp|thuật\s+toán|bài\s+toán|"
    r"module|method|phương\s+thức|decorator|generator|snippet)\b"
    # Vietnamese "viết/tạo/... bằng python" & "code python"
    r"|\b(?:viết|tạo|sinh|lập\s+trình)\s+(?:bằng\s+)?python\b"
    r"|\bcode\s+python\b"
    # Vietnamese task verbs paired with "bằng/trong/với python" (excluding conceptual phrases)
    r"|\b(?:tính(?!\s+(?:năng|chất|đa\s+hình|kế\s+thừa|đóng\s+gói|trừu\s+tượng|bất\s+biến))|"
    r"tìm(?!\s+hiểu)|sắp\s+xếp|kiểm\s+tra|đếm|lọc|chuyển\s+đổi|đảo\s+ngược|"
    r"giải(?!\s+thích)|phân\s+tích(?!\s+(?:sự\s+)?khác)|đọc|ghi|tách|gộp|chuẩn\s+hóa)\b"
    r".*\b(?:bằng|trong|với)\s+python\b"
    r"|\b(?:bằng|với)\s+python\b.*\b(?:tính(?!\s+(?:năng|chất))|tìm(?!\s+hiểu)|"
    r"sắp\s+xếp|kiểm\s+tra|đếm|lọc|giải(?!\s+thích))\b"
    # Vietnamese & English debug / fix / refactor / optimize prompts
    r"|\bsửa\s+(?:lỗi\s+)?(?:đoạn\s+)?(?:code|hàm|chương\s+trình|script)\b"
    r"|\bfix\s+(?:this|my|the|lỗi)?.*\b(?:python|code|function|script|bug)\b"
    r"|\b(?:debug|refactor|optimize|tối\s+ưu)\b.*\b(?:code|hàm|function|script|python)\b"
    # English creation / implementation prompts
    r"|\b(?:write|create|generate|build|code|give\s+me|show\s+me|provide|make)\s+"
    r"(?:a\s+|an\s+|me\s+a\s+|me\s+|some\s+|the\s+)?"
    r"(?:(?:simple|clean|short|small|standalone|recursive|iterative|efficient|fast)\s+)?"
    r"(?:python\s+)?"
    r"(?:function|code|script|program|class|algorithm|snippet|solution|method|"
    r"decorator|generator|implementation)\b"
    r"|\b(?:solve|sort|parse|convert|calculate|compute|check|find|reverse|merge|"
    r"filter|count|validate)\b.*\bin\s+python\b"
    r"|\bhow\s+to\s+(?:code|implement)\b"
    # Prompt already contains fenced Python block or def/class definition
    r"|```(?:python3?|py3?)\b"
    r"|\bdef\s+[a-z_][a-z0-9_]*\s*\("
    r"|\bclass\s+[A-Z][A-Za-z0-9_]*\s*[:(]",
    re.IGNORECASE,
)
_NOUN_CODING_RE = re.compile(
    r"\bpython\s+(?:code|script|function|program|solution|snippet)\b",
    re.IGNORECASE,
)
_CONCEPTUAL_QA_PREFIX_RE = re.compile(
    r"^\s*(?:what\s+(?:is|are|does|do)|why\s+(?:is|are|does|do)|"
    r"how\s+(?:does|do)\b|explain\b|(?:hãy\s+)?giải\s+thích\b)",
    re.IGNORECASE,
)
_STANDALONE_IMPLEMENT_RE = re.compile(
    r"\bimplement\s+(?!that\b|this\s+is\b)[a-zA-Z_]",
    re.IGNORECASE,
)
_CONCEPTUAL_IMPLEMENT_RE = re.compile(
    r"^\s*(?:how|what|why)\s+(?:does|do|did)\b.*\bimplement\b",
    re.IGNORECASE | re.DOTALL,
)
_FENCED_BLOCK_RE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)
_UNCLOSED_ANY_FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*)\Z", re.DOTALL)
_UNFENCED_CODE_START_RE = re.compile(
    r"^\s*(?:(?:async\s+)?def\s+[a-zA-Z_]\w*\s*\(|"
    r"class\s+[a-zA-Z_]\w*\s*[:(]|"
    r"import\s+[a-zA-Z_]|"
    r"from\s+[a-zA-Z_.][a-zA-Z0-9_.]*\s+import\s+|"
    r"for\s+.+\s+in\s+|"
    r"while\s+.+:|"
    r"assert\s+|"
    r"print\s*\(|"
    r"[a-zA-Z_]\w*\s*(?::\s*[^=\n]+)?=\s*(?!=))",
)
_CRITIC_HEADER_RE = re.compile(r"^\s*(?:AGREES|DISAGREEMENTS|UNTESTED):", re.IGNORECASE)
_INLINE_ASSERT_RE = re.compile(r"^\s*assert\b", re.MULTILINE)
_WORD_RE = re.compile(r"[a-zA-Z0-9_À-ỹ]{3,}")

_CODING_GENERATOR_PROMPT = """You are Agent 1 (Python Coder). Write clean, standalone Python code matching the exact function name and signature requested, handling all edge cases without mutating inputs unless asked.
Output exactly two fenced blocks:
1. ```python
<complete function implementation>
```
2. ```tests
<3 to 5 self-contained assert statements testing normal and edge cases>
```"""

_CODING_GENERATOR_DEFENSIVE_PROMPT = """You are Agent B (Defensive Python Coder & Adversarial Tester). Independently solve the task with an alternative clean implementation focused on edge-case invariants (empty inputs, boundary values, duplicates, zero/negative numbers, non-mutation of inputs) and write adversarial tests designed to catch subtle bugs.
Output exactly two fenced blocks:
1. ```python
<complete function implementation>
```
2. ```tests
<3 to 5 self-contained adversarial assert statements testing normal, boundary, and tricky edge cases>
```"""

_CODING_CRITIC_PROMPT = """You are Agent 2 (Python Code Reviewer). Audit Agent 1's code against the prompt and sandbox output. Check off-by-one errors, input mutation, empty inputs, and edge cases.
Write DISAGREEMENTS and UNTESTED in the same language as the user's Question (Vietnamese if Vietnamese, English if English).
Respond starting with these 3 lines:
AGREES: yes or no
DISAGREEMENTS: short reason or none
UNTESTED: edge cases not covered or none

If the sandbox failed or you found a bug, provide the full corrected standalone function in a ```python block."""

_CODING_DEBATE_REFEREE_PROMPT = """You are the Round 3 Debate Referee for Python code. Two independent agents solved the task and cross-tested each other's code in a sandbox.
Compare Agent A and Agent B's implementations and sandbox results, highlight exact disagreements/bugs, and produce the best complete standalone Python implementation.
Write DISAGREEMENTS and UNTESTED in the same language as the user's Question (Vietnamese if Vietnamese, English if English).
Respond starting with these 3 lines:
AGREES: yes or no
DISAGREEMENTS: concise summary of where Agent A and B differed or failed
UNTESTED: edge cases still not covered or none

Then provide the final complete Python function in a ```python block."""

_QA_GENERATOR_PROMPT = """You are Agent 1 (Python Assistant). Answer concisely in the user's language (Vietnamese or English).
Treat any runtime Python API inspection facts as ground truth:
- If an API/parameter is [DOES NOT EXIST] or [PARAM ... DOES NOT EXIST], state clearly it does NOT exist and set "abstained": true, "code": null.
- If source code/context is missing, or the question is subjective or about an unreleased version, set "abstained": true.
Return ONLY valid JSON with keys: "answer" (str), "code" (str|null), "abstained" (bool), "confidence_score" (0.0-1.0), "untested_areas" (list[str])."""

_QA_CRITIC_PROMPT = """You are Agent 2 (Verifier). Audit Agent 1's answer against the prompt and runtime API facts.
Write "disagreements", "untested_areas", and any "revised_answer" in the same language as the user's Question (Vietnamese if Vietnamese, English if English).
If Agent 1 missed a key parameter, contradicted runtime docs, or failed to abstain on a missing API/context, set "agrees": false and provide a complete corrected "revised_answer".
Return ONLY valid JSON with keys: "agrees" (bool), "disagreements" (list[str]), "revised_answer" (str|null), "abstained" (bool), "untested_areas" (list[str]), "confidence_score" (0.0-1.0)."""

_QA_DEBATE_REFEREE_PROMPT = """You are the Round 3 Debate Referee. Two independent agents answered the same Python question and disagreed.
Compare both answers against the question and any runtime Python API inspection facts. Never hide disagreements; summarize the conflict clearly.
Write "disagreements", "untested_areas", and "final_answer" in the same language as the user's Question (Vietnamese if Vietnamese, English if English).
Return ONLY valid JSON with keys: "resolved" (bool), "disagreements" (list[str]), "final_answer" (str), "abstained" (bool), "untested_areas" (list[str]), "confidence_score" (0.0-1.0)."""


_VI_DIACRITIC_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    re.IGNORECASE,
)
_VI_PLAIN_CUE_RE = re.compile(
    r"\b(?:viet|tao|ham|doan|tinh|kiem|tra|giai|thich|sua|loi|tieng|trong|cua|khong|giup|cho|toi|minh|dung|sao|nhu|the|nao)\b",
    re.IGNORECASE,
)

_LOCALIZED_MESSAGES: dict[str, dict[str, str]] = {
    "critic_flagged": {
        "vi": "Agent phản biện phát hiện nguy cơ lỗi logic hoặc thiếu trường hợp biên.",
        "en": "Critic flagged potential logic or edge-case issues.",
    },
    "critic_code_failed": {
        "vi": "Code sửa do Agent phản biện đề xuất bị lỗi Sandbox nên giữ lại bản của Generator.",
        "en": "Critic proposed revised code that failed sandbox; kept Generator code.",
    },
    "cross_a_failed": {
        "vi": "Kiểm thử chéo Lượt 1: Agent A lỗi Sandbox trong khi Agent B chạy đạt.",
        "en": "Round 1 cross-testing: Agent A failed sandbox while Agent B passed.",
    },
    "cross_b_failed": {
        "vi": "Kiểm thử chéo Lượt 1: Agent B lỗi Sandbox trong khi Agent A chạy đạt.",
        "en": "Round 1 cross-testing: Agent B failed sandbox while Agent A passed.",
    },
    "cross_referee_resolved": {
        "vi": "Kiểm thử chéo Lượt 1 chưa đạt đồng thuận; đã tổng hợp qua Trọng tài Lượt 3.",
        "en": "Round 1 cross-testing failed to reach consensus; resolved via Round 3 Referee.",
    },
    "referee_b_conflict": {
        "vi": "Code của Trọng tài chạy đạt test của Agent B nhưng xung đột với test của Agent A.",
        "en": "Referee code passed Agent B's tests but conflicted with Agent A's self-tests.",
    },
    "qa_critic_disagreed": {
        "vi": "Agent phản biện không đồng tình với câu trả lời ban đầu của Generator.",
        "en": "Critic disagreed with Generator's initial answer.",
    },
    "qa_round1_disagreed": {
        "vi": "Agent A và Agent B trả lời khác nhau ở Lượt 1; đã đối chiếu qua Trọng tài.",
        "en": "Agent A and Agent B disagreed in Round 1 independent answers.",
    },
    "no_runtime_tool": {
        "vi": "Chưa có công cụ runtime hoặc Sandbox phù hợp để kiểm chứng trực tiếp câu hỏi này.",
        "en": "No runtime tool or sandbox verification available for this query.",
    },
    "no_self_tests": {
        "vi": "Generator chưa kèm bộ test assert tự kiểm tra.",
        "en": "No self-tests provided by generator.",
    },
}


def detect_prompt_language(prompt: str) -> Literal["vi", "en"]:
    """Detect whether the user prompt is Vietnamese (`vi`) or English (`en`)."""
    if _VI_DIACRITIC_RE.search(prompt) or _VI_PLAIN_CUE_RE.search(prompt):
        return "vi"
    return "en"


def _localized(lang: Literal["vi", "en"], key: str) -> str:
    return _LOCALIZED_MESSAGES[key][lang]


def _language_instruction(prompt: str) -> str:
    lang = detect_prompt_language(prompt)
    return (
        "Target Output Language: Vietnamese (Tiếng Việt)"
        if lang == "vi"
        else "Target Output Language: English"
    )


def _is_coding_task(prompt: str, api_results: list[ApiCheckResult]) -> bool:
    """Return True for standalone Python coding tasks without missing-API traps."""
    if any(not r.exists or r.param_exists is False for r in api_results):
        return False
    if _CODING_PROMPT_RE.search(prompt):
        return True
    if _NOUN_CODING_RE.search(prompt) and not _CONCEPTUAL_QA_PREFIX_RE.search(prompt):
        return True
    return bool(
        _STANDALONE_IMPLEMENT_RE.search(prompt) and not _CONCEPTUAL_IMPLEMENT_RE.search(prompt)
    )


def _is_real_python_ast(tree: ast.Module) -> bool:
    """Return True if an AST module contains genuine executable Python statements."""
    if not tree.body:
        return False
    for node in tree.body:
        if isinstance(
            node,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
                ast.Import,
                ast.ImportFrom,
                ast.For,
                ast.AsyncFor,
                ast.While,
                ast.If,
                ast.With,
                ast.AsyncWith,
                ast.Try,
                ast.Assert,
                ast.Assign,
                ast.AugAssign,
                ast.Return,
                ast.Raise,
            ),
        ):
            return True
        if isinstance(node, ast.AnnAssign) and node.value is not None:
            return True
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            return True
    return False


def _extract_unfenced_python(text: str) -> str | None:
    """Extract raw unfenced Python scripts/functions while rejecting plain prose."""
    stripped = text.strip()
    if not stripped or _CRITIC_HEADER_RE.match(stripped):
        return None

    try:
        tree = ast.parse(stripped)
    except SyntaxError:
        tree = None
    if tree is not None and _is_real_python_ast(tree):
        return stripped

    lines = stripped.splitlines()
    first_def_idx: int | None = None
    for idx, line in enumerate(lines):
        if _CRITIC_HEADER_RE.match(line):
            continue
        if first_def_idx is None and re.match(r"^\s*(?:async\s+)?def\s+[a-zA-Z_]\w*\s*\(", line):
            first_def_idx = idx
        if not _UNFENCED_CODE_START_RE.match(line):
            continue
        candidate = "\n".join(lines[idx:]).strip()
        try:
            cand_tree = ast.parse(candidate)
        except SyntaxError:
            continue
        if _is_real_python_ast(cand_tree):
            return candidate

    if first_def_idx is not None:
        return "\n".join(lines[first_def_idx:]).strip()
    return None


def _is_json_literal_block(body: str) -> bool:
    """Return True if a fenced body is a pure JSON object or array rather than Python code."""
    stripped = body.lstrip()
    if not stripped.startswith(("{", "[")):
        return False
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return False
    return isinstance(parsed, (dict, list))


def _extract_fenced_python_from_prose(text: str) -> str | None:
    """Strictly extract a Python or unlabeled code fence from Q&A prose (never non-Python fences)."""
    explicit_py: str | None = None
    unlabeled: str | None = None
    last_end = 0

    for match in _FENCED_BLOCK_RE.finditer(text):
        last_end = match.end()
        lang = match.group(1).strip().lower()
        body = match.group(2).strip()
        if not body or lang in NON_PYTHON_FENCE_LANGS:
            continue
        if lang in PYTHON_FENCE_LANGS:
            if explicit_py is None:
                explicit_py = body
        elif lang == "" and unlabeled is None and not _is_json_literal_block(body):
            unlabeled = body

    tail = text[last_end:]
    unclosed = _UNCLOSED_ANY_FENCE_RE.search(tail)
    if unclosed:
        lang = unclosed.group(1).strip().lower()
        body = unclosed.group(2).strip()
        if body and lang not in NON_PYTHON_FENCE_LANGS:
            if lang in PYTHON_FENCE_LANGS and explicit_py is None:
                explicit_py = body
            elif lang == "" and unlabeled is None and not _is_json_literal_block(body):
                unlabeled = body

    return explicit_py or unlabeled


def extract_code_and_tests(text: str) -> tuple[str | None, str | None]:
    """Extract implementation code and self-tests from fenced Markdown blocks or raw Python."""
    py_blocks: list[str] = []
    unlabeled_blocks: list[str] = []
    explicit_tests: str | None = None
    saw_any_fence = False
    last_end = 0

    for match in _FENCED_BLOCK_RE.finditer(text):
        saw_any_fence = True
        last_end = match.end()
        lang = match.group(1).strip().lower()
        cleaned = match.group(2).strip()
        if not cleaned:
            continue
        if lang in {"tests", "test"}:
            if explicit_tests is None:
                explicit_tests = cleaned
        elif lang in NON_PYTHON_FENCE_LANGS:
            continue
        elif lang in PYTHON_FENCE_LANGS:
            py_blocks.append(cleaned)
        elif lang == "":
            unlabeled_blocks.append(cleaned)

    tail = text[last_end:]
    unclosed = _UNCLOSED_ANY_FENCE_RE.search(tail)
    if unclosed:
        saw_any_fence = True
        lang = unclosed.group(1).strip().lower()
        cleaned = unclosed.group(2).strip()
        if cleaned:
            if lang in {"tests", "test"}:
                if explicit_tests is None:
                    explicit_tests = cleaned
            elif lang in PYTHON_FENCE_LANGS:
                py_blocks.append(cleaned)
            elif lang == "":
                unlabeled_blocks.append(cleaned)

    code_block: str | None = None
    tests_block: str | None = explicit_tests

    if py_blocks:
        code_block = py_blocks[0]
        if tests_block is None:
            if len(py_blocks) >= 2:
                tests_block = py_blocks[1]
            else:
                for cand in unlabeled_blocks:
                    if _has_inline_asserts(cand):
                        tests_block = cand
                        break
                    try:
                        cand_tree = ast.parse(cand)
                    except SyntaxError:
                        continue
                    if _is_real_python_ast(cand_tree):
                        tests_block = cand
                        break
    elif unlabeled_blocks:
        code_block = unlabeled_blocks[0]
        if tests_block is None and len(unlabeled_blocks) >= 2:
            tests_block = unlabeled_blocks[1]
    elif not saw_any_fence:
        code_block = _extract_unfenced_python(text)

    return code_block, tests_block


def _parse_critic_markdown(text: str) -> tuple[bool, list[str], list[str], str | None]:
    """Parse structured header lines and optional revised ```python code from Critic/Referee output."""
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
    """Parse a JSON object from raw LLM output, handling fences and surrounding prose."""
    cleaned = raw_content.strip()
    if not cleaned:
        return None

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    last_end = 0
    for match in _FENCED_BLOCK_RE.finditer(cleaned):
        last_end = match.end()
        lang = match.group(1).strip().lower()
        if lang not in {"", "json"}:
            continue
        body = match.group(2).strip()
        if not body:
            continue
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed

    tail = cleaned[last_end:]
    unclosed = _UNCLOSED_ANY_FENCE_RE.search(tail)
    if unclosed and unclosed.group(1).strip().lower() in {"", "json"}:
        body = unclosed.group(2).strip()
        if body:
            try:
                parsed = json.loads(body)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass

    decoder = json.JSONDecoder()
    pos = 0
    while True:
        start = cleaned.find("{", pos)
        if start == -1:
            break
        try:
            obj, _end = decoder.raw_decode(cleaned, start)
        except json.JSONDecodeError:
            pos = start + 1
            continue
        if isinstance(obj, dict):
            return obj
        pos = start + 1

    return None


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


def _parse_qa_payload(raw_content: str) -> tuple[str, str | None, bool, float, list[str]]:
    """Normalize a Q&A agent JSON payload with safe fallback on malformed JSON."""
    data = _extract_json_dict(raw_content)
    if data is not None:
        answer = _str_or_none(data.get("answer")) or raw_content.strip()
        abstained = bool(data.get("abstained", False))
        raw_code = _str_or_none(data.get("code"))
        code: str | None = None
        if raw_code:
            extracted = extract_python_code(raw_code)
            code = extracted or None
        elif not abstained:
            code = _extract_fenced_python_from_prose(answer)
        conf = _clamp_score(data.get("confidence_score"), default=0.5)
        untested = _str_list(data.get("untested_areas"))
        return answer, code, abstained, conf, untested

    answer = raw_content.strip()
    code = _extract_fenced_python_from_prose(answer)
    return answer, code, False, 0.5, []


def _parses_cleanly(code: str) -> bool:
    try:
        ast.parse(code)
    except SyntaxError:
        return False
    return True


def _has_inline_asserts(code: str | None) -> bool:
    """Return True if `code` contains at least one executable `assert` statement."""
    if not code or not code.strip():
        return False
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return bool(_INLINE_ASSERT_RE.search(code))
    return any(isinstance(node, ast.Assert) for node in ast.walk(tree))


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


def _qa_candidates_agree(
    *,
    ans_a: str,
    abs_a: bool,
    used_fake_a: bool,
    ans_b: str,
    abs_b: bool,
    used_fake_b: bool,
    api_results: list[ApiCheckResult],
) -> bool:
    """Determine deterministically whether two independent Q&A answers agree."""
    if abs_a != abs_b or used_fake_a != used_fake_b:
        return False
    if abs_a and abs_b:
        return True

    candidate_tokens: set[str] = set()
    for item in api_results:
        if item.exists:
            candidate_tokens.update(item.parameters)
            if item.query == "builtins.dict.get":
                candidate_tokens.add("None")
            else:
                candidate_tokens.add(item.query.rsplit(".", 1)[-1])

    if candidate_tokens:
        matched_a = {
            tok for tok in candidate_tokens if re.search(rf"\b{re.escape(tok)}\b", ans_a)
        }
        matched_b = {
            tok for tok in candidate_tokens if re.search(rf"\b{re.escape(tok)}\b", ans_b)
        }
        if matched_a or matched_b:
            return bool(matched_a and matched_a == matched_b)

    words_a = set(_WORD_RE.findall(ans_a.lower()))
    words_b = set(_WORD_RE.findall(ans_b.lower()))
    if not words_a or not words_b:
        return False
    return (len(words_a & words_b) / len(words_a | words_b)) >= 0.25


def _merge_unique(items: list[str], extra: list[str]) -> list[str]:
    merged = list(items)
    for item in extra:
        if item not in merged:
            merged.append(item)
    return merged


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
        return (0.75 if agents_agree else 0.55), ConfidenceLevel.UNVERIFIED

    if agents_agree:
        avg = sum(raw_confidences) / len(raw_confidences) if raw_confidences else 0.65
        return min(max(avg, 0.0), 0.70), ConfidenceLevel.PARTIAL

    return 0.35, ConfidenceLevel.UNVERIFIED


class CalibratorProtocol(Protocol):
    """Protocol for an optional learned post-hoc confidence calibrator."""

    def predict_proba(self, response: VerifiedResponse) -> float:
        """Return calibrated probability in [0, 1] for a VerifiedResponse."""
        ...


EventCallback = Callable[[dict[str, Any]], Awaitable[None] | None]


async def _emit_step(
    on_event: EventCallback | None,
    *,
    node: str,
    label: str,
    status: str,
    ms: float | None = None,
    detail: str = "",
) -> None:
    """Invoke optional progress callback with a normalized SSE step payload."""
    if on_event is None:
        return
    payload: dict[str, Any] = {
        "node": node,
        "label": label,
        "status": status,
        "ms": round(ms, 1) if ms is not None else None,
        "detail": detail,
    }
    maybe_awaitable = on_event(payload)
    if inspect.isawaitable(maybe_awaitable):
        await maybe_awaitable


class MultiAgentConsensus:
    """Multi-agent verifier supporting FAST, STANDARD, and DEEP (Conditional Debate) modes."""

    def __init__(
        self,
        generator_client: LLMClient,
        critic_client: LLMClient | None = None,
        *,
        referee_client: LLMClient | None = None,
        mode: VerificationMode = VerificationMode.STANDARD,
        sandbox_timeout: float = 10.0,
        temperature: float = 0.0,
        calibrator: CalibratorProtocol | None = None,
    ) -> None:
        self.generator_client = generator_client
        self.critic_client = critic_client or generator_client
        self.referee_client = referee_client or self.critic_client
        self.mode = mode
        self.sandbox_timeout = sandbox_timeout
        self.temperature = temperature
        self.calibrator = calibrator

    async def run(
        self,
        prompt: str,
        on_event: EventCallback | None = None,
    ) -> VerifiedResponse:
        """Execute API inspection, generation, sandbox check, critique/debate, and calibration."""
        start = time.perf_counter()
        await _emit_step(
            on_event,
            node="api_inspector",
            label="API Inspector",
            status="running",
            detail="Inspecting prompt symbols",
        )
        t_api = time.perf_counter()
        api_results = inspect_prompt_apis(prompt)
        api_ms = (time.perf_counter() - t_api) * 1000.0
        missing_count = sum(1 for r in api_results if not r.exists or r.param_exists is False)
        api_detail = (
            f"Checked {len(api_results)} symbol(s), {missing_count} missing"
            if api_results
            else "No Python API symbols detected"
        )
        await _emit_step(
            on_event,
            node="api_inspector",
            label="API Inspector",
            status="done",
            ms=api_ms,
            detail=api_detail,
        )
        claims = [
            Claim(
                text=r.detail,
                status=ClaimStatus.VERIFIED,
                evidence=r.signature or r.detail,
                source=r.source,
            )
            for r in api_results
        ]

        is_coding = _is_coding_task(prompt, api_results)
        if self.mode == VerificationMode.DEEP:
            if is_coding:
                response = await self._run_coding_debate(
                    prompt, api_results, claims, on_event=on_event
                )
            else:
                response = await self._run_qa_debate(
                    prompt, api_results, claims, on_event=on_event
                )
        elif is_coding:
            response = await self._run_coding_pipeline(
                prompt, api_results, claims, on_event=on_event
            )
        else:
            response = await self._run_qa_pipeline(
                prompt, api_results, claims, on_event=on_event
            )

        response.total_latency_ms = (time.perf_counter() - start) * 1000.0
        return response

    async def _run_coding_pipeline(
        self,
        prompt: str,
        api_results: list[ApiCheckResult],
        claims: list[Claim],
        *,
        on_event: EventCallback | None = None,
    ) -> VerifiedResponse:
        await _emit_step(
            on_event,
            node="round1",
            label="Generator",
            status="running",
            detail="Generating code & self-tests",
        )
        t_gen = time.perf_counter()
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
        gen_ms = (time.perf_counter() - t_gen) * 1000.0
        await _emit_step(
            on_event,
            node="round1",
            label="Generator",
            status="done",
            ms=gen_ms,
            detail="Code & self-tests generated" if code else "No code block found",
        )

        exec_result: ExecutionResult | None = None
        if code:
            await _emit_step(
                on_event,
                node="sandbox",
                label="Sandbox",
                status="running",
                detail="Running Python sandbox",
            )
            t_sb = time.perf_counter()
            exec_result = await run_python_sandbox_async(
                code,
                self_tests or "",
                timeout_seconds=self.sandbox_timeout,
            )
            sb_ms = (time.perf_counter() - t_sb) * 1000.0
            await _emit_step(
                on_event,
                node="sandbox",
                label="Sandbox",
                status="done" if exec_result.passed else "failed",
                ms=sb_ms,
                detail=(
                    "Self-tests passed"
                    if exec_result.passed
                    else f"Failed (exit={exec_result.exit_code})"
                ),
            )
        else:
            await _emit_step(
                on_event,
                node="sandbox",
                label="Sandbox",
                status="skipped",
                detail="No Python code to execute",
            )

        lang = detect_prompt_language(prompt)
        agents_agree = True
        disagreements: list[str] = []
        untested_areas: list[str] = []

        if self.mode != VerificationMode.FAST:
            await _emit_step(
                on_event,
                node="critic",
                label="Critic",
                status="running",
                detail="Auditing code & sandbox result",
            )
            t_cr = time.perf_counter()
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
                disagreements = [_localized(lang, "critic_flagged")]

            if revised_code and revised_code != code:
                cand_exec = await run_python_sandbox_async(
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
                    disagreements.append(_localized(lang, "critic_code_failed"))
            cr_ms = (time.perf_counter() - t_cr) * 1000.0
            await _emit_step(
                on_event,
                node="critic",
                label="Critic",
                status="done",
                ms=cr_ms,
                detail="Agreed" if agents_agree else "Flagged issues",
            )
        else:
            await _emit_step(
                on_event,
                node="critic",
                label="Critic",
                status="skipped",
                detail="Skipped in FAST mode",
            )

        return await self._finalize_with_events(
            on_event=on_event,
            lang=lang,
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

    def _uses_same_debate_model(self) -> bool:
        """Return True when Agent A and Agent B share the same client or model name."""
        if self.generator_client is self.critic_client:
            return True
        gen_model = getattr(self.generator_client, "model", None)
        critic_model = getattr(self.critic_client, "model", None)
        return gen_model is not None and gen_model == critic_model

    async def _run_coding_debate(
        self,
        prompt: str,
        api_results: list[ApiCheckResult],
        claims: list[Claim],
        *,
        on_event: EventCallback | None = None,
    ) -> VerifiedResponse:
        await _emit_step(
            on_event,
            node="round1",
            label="Round 1 Debate",
            status="running",
            detail="Running Agent A & Agent B in parallel",
        )
        t_r1 = time.perf_counter()
        msgs_a = [
            Message(role="system", content=_CODING_GENERATOR_PROMPT),
            Message(role="user", content=prompt),
        ]
        if self._uses_same_debate_model():
            msgs_b = [
                Message(role="system", content=_CODING_GENERATOR_DEFENSIVE_PROMPT),
                Message(role="user", content=prompt),
            ]
            temp_b = max(self.temperature, 0.35)
        else:
            msgs_b = msgs_a
            temp_b = self.temperature
        gen_a_resp, gen_b_resp = await asyncio.gather(
            self.generator_client.generate(
                msgs_a, temperature=self.temperature, json_mode=False, max_tokens=768
            ),
            self.critic_client.generate(
                msgs_b, temperature=temp_b, json_mode=False, max_tokens=768
            ),
        )
        usages: list[UsageMetrics] = [gen_a_resp.usage, gen_b_resp.usage]

        code_a, tests_a = extract_code_and_tests(gen_a_resp.content)
        code_b, tests_b = extract_code_and_tests(gen_b_resp.content)
        r1_ms = (time.perf_counter() - t_r1) * 1000.0
        await _emit_step(
            on_event,
            node="round1",
            label="Round 1 Debate",
            status="done",
            ms=r1_ms,
            detail="2 candidate solutions generated",
        )

        await _emit_step(
            on_event,
            node="sandbox",
            label="Cross-Test Sandbox",
            status="running",
            detail="Cross-testing Agent A & B",
        )
        t_sb = time.perf_counter()

        async def _run_if(cond: bool, src: str | None, tst: str | None) -> ExecutionResult | None:
            if not cond or not src:
                return None
            return await run_python_sandbox_async(
                src, tst or "", timeout_seconds=self.sandbox_timeout
            )

        a_own, b_own, a_cross, b_cross = await asyncio.gather(
            _run_if(bool(code_a), code_a, tests_a),
            _run_if(bool(code_b), code_b, tests_b),
            _run_if(bool(code_a and tests_b), code_a, tests_b),
            _run_if(bool(code_b and tests_a), code_b, tests_a),
        )

        a_all_pass = bool(a_own and a_own.passed and (a_cross is None or a_cross.passed))
        b_all_pass = bool(b_own and b_own.passed and (b_cross is None or b_cross.passed))
        sb_ms = (time.perf_counter() - t_sb) * 1000.0
        if a_all_pass and b_all_pass:
            sb_status, sb_detail = "done", "Both passed cross-tests"
        elif a_all_pass or b_all_pass:
            sb_status, sb_detail = "done", "One candidate passed cross-tests"
        else:
            sb_status, sb_detail = "failed", "Both candidates failed cross-tests"
        await _emit_step(
            on_event,
            node="sandbox",
            label="Cross-Test Sandbox",
            status=sb_status,
            ms=sb_ms,
            detail=sb_detail,
        )

        lang = detect_prompt_language(prompt)
        disagreements: list[str] = []
        untested_areas: list[str] = []

        if a_all_pass and b_all_pass:
            final_code = code_b
            final_tests = tests_b or tests_a
            final_exec = b_cross or b_own
            final_answer = gen_b_resp.content.strip()
            agents_agree = True
            await _emit_step(
                on_event,
                node="referee",
                label="Referee",
                status="skipped",
                detail="Consensus reached without Round 3",
            )
        elif a_all_pass != b_all_pass:
            if b_all_pass:
                final_code = code_b
                final_tests = tests_b or tests_a
                final_exec = b_cross or b_own
                final_answer = gen_b_resp.content.strip()
                disagreements.append(_localized(lang, "cross_a_failed"))
                both_suites = bool(b_own and b_own.passed and b_cross and b_cross.passed)
            else:
                final_code = code_a
                final_tests = tests_a or tests_b
                final_exec = a_cross or a_own
                final_answer = gen_a_resp.content.strip()
                disagreements.append(_localized(lang, "cross_b_failed"))
                both_suites = bool(a_own and a_own.passed and a_cross and a_cross.passed)
            agents_agree = both_suites
            await _emit_step(
                on_event,
                node="referee",
                label="Referee",
                status="skipped",
                detail="Consensus reached without Round 3",
            )
        else:
            await _emit_step(
                on_event,
                node="referee",
                label="Referee",
                status="running",
                detail="Resolving cross-test conflict",
            )
            t_ref = time.perf_counter()
            referee_prompt = self._build_coding_debate_prompt(
                prompt=prompt,
                code_a=code_a,
                tests_a=tests_a,
                a_own=a_own,
                a_cross=a_cross,
                code_b=code_b,
                tests_b=tests_b,
                b_own=b_own,
                b_cross=b_cross,
            )
            ref_resp = await self.referee_client.generate(
                [
                    Message(role="system", content=_CODING_DEBATE_REFEREE_PROMPT),
                    Message(role="user", content=referee_prompt),
                ],
                temperature=self.temperature,
                json_mode=False,
                max_tokens=768,
            )
            usages.append(ref_resp.usage)

            ref_agrees, ref_disagreements, ref_untested, revised_code = _parse_critic_markdown(
                ref_resp.content
            )
            disagreements = ref_disagreements or [_localized(lang, "cross_referee_resolved")]
            untested_areas.extend(ref_untested)

            combined_tests = "\n".join(t for t in (tests_a, tests_b) if t) or None
            fallback_code, fallback_tests, fallback_exec, fallback_answer = self._pick_best_coding(
                code_a=code_a,
                tests_a=tests_a,
                a_own=a_own,
                ans_a=gen_a_resp.content.strip(),
                code_b=code_b,
                tests_b=tests_b,
                b_own=b_own,
                ans_b=gen_b_resp.content.strip(),
            )

            final_code = fallback_code
            final_tests = fallback_tests
            final_exec = fallback_exec
            final_answer = fallback_answer
            agents_agree = False

            if revised_code:
                cand_exec = await run_python_sandbox_async(
                    revised_code,
                    combined_tests or "",
                    timeout_seconds=self.sandbox_timeout,
                )
                neither_passed = not (a_own and a_own.passed) and not (b_own and b_own.passed)
                if cand_exec.passed:
                    final_code = revised_code
                    final_tests = combined_tests
                    final_exec = cand_exec
                    final_answer = ref_resp.content.strip()
                    agents_agree = ref_agrees
                elif tests_b and tests_b != combined_tests:
                    ref_b_exec = await run_python_sandbox_async(
                        revised_code,
                        tests_b,
                        timeout_seconds=self.sandbox_timeout,
                    )
                    if ref_b_exec.passed:
                        final_code = revised_code
                        final_tests = tests_b
                        final_exec = ref_b_exec
                        final_answer = ref_resp.content.strip()
                        agents_agree = False
                        disagreements.append(_localized(lang, "referee_b_conflict"))
                    elif neither_passed and _parses_cleanly(revised_code):
                        final_code = revised_code
                        final_tests = combined_tests
                        final_exec = cand_exec
                        final_answer = ref_resp.content.strip()
                elif neither_passed and _parses_cleanly(revised_code):
                    final_code = revised_code
                    final_tests = combined_tests
                    final_exec = cand_exec
                    final_answer = ref_resp.content.strip()
            ref_ms = (time.perf_counter() - t_ref) * 1000.0
            await _emit_step(
                on_event,
                node="referee",
                label="Referee",
                status="done",
                ms=ref_ms,
                detail=(
                    "Referee passed sandbox"
                    if final_exec and final_exec.passed
                    else "Referee synthesis complete"
                ),
            )

        return await self._finalize_with_events(
            on_event=on_event,
            lang=lang,
            answer=final_answer,
            code=final_code,
            self_tests=final_tests,
            exec_result=final_exec,
            api_results=api_results,
            claims=claims,
            disagreements=disagreements,
            untested_areas=untested_areas,
            agents_agree=agents_agree,
            abstained=False,
            raw_confidences=[0.85 if final_exec and final_exec.passed else 0.3],
            usages=usages,
        )

    async def _run_qa_pipeline(
        self,
        prompt: str,
        api_results: list[ApiCheckResult],
        claims: list[Claim],
        *,
        on_event: EventCallback | None = None,
    ) -> VerifiedResponse:
        await _emit_step(
            on_event,
            node="round1",
            label="Generator",
            status="running",
            detail="Generating grounded answer",
        )
        t_gen = time.perf_counter()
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

        answer, code, abstained, gen_conf, untested_areas = _parse_qa_payload(gen_resp.content)
        missing_apis = [r for r in api_results if not r.exists or r.param_exists is False]
        used_fake_api = self._check_fake_api_usage(code, missing_apis)
        gen_ms = (time.perf_counter() - t_gen) * 1000.0
        await _emit_step(
            on_event,
            node="round1",
            label="Generator",
            status="done",
            ms=gen_ms,
            detail="Abstained" if abstained else "Answer generated",
        )
        exec_result = await self._maybe_run_qa_sandbox(
            code=code,
            abstained=abstained,
            missing_apis=missing_apis,
            used_fake_api=used_fake_api,
            on_event=on_event,
        )

        lang = detect_prompt_language(prompt)
        agents_agree = True
        disagreements: list[str] = []
        raw_confidences = [gen_conf]

        # Adaptive routing (FR-05): skip redundant Critic if runtime inspection already proved
        # a missing API/param and Generator cleanly abstained without hallucinating code.
        skip_redundant_critic = bool(missing_apis and abstained and not used_fake_api)
        if self.mode != VerificationMode.FAST and not skip_redundant_critic:
            await _emit_step(
                on_event,
                node="critic",
                label="Critic",
                status="running",
                detail="Verifying answer against API facts",
            )
            t_cr = time.perf_counter()
            critic_prompt = self._build_critic_prompt(
                prompt=prompt,
                api_evidence_text=api_evidence_text,
                answer=answer,
                code=code,
                self_tests=None,
                exec_result=exec_result,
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
                    disagreements = [_localized(lang, "qa_critic_disagreed")]
                critic_abstained = bool(critic_data.get("abstained", abstained))
                raw_confidences.append(
                    _clamp_score(critic_data.get("confidence_score"), default=0.5)
                )
                untested_areas = _merge_unique(
                    untested_areas, _str_list(critic_data.get("untested_areas"))
                )

                revised_answer = _str_or_none(critic_data.get("revised_answer"))
                revised_raw_code = _str_or_none(critic_data.get("code"))
                revised_code: str | None = (
                    extract_python_code(revised_raw_code) or None if revised_raw_code else None
                )
                if revised_answer and len(revised_answer) >= 20 and (
                    not agents_agree or critic_abstained
                ):
                    answer = revised_answer
                if revised_code is None and revised_answer and not critic_abstained:
                    revised_code = _extract_fenced_python_from_prose(revised_answer)
                abstained = critic_abstained

                if revised_code and revised_code != code and not abstained:
                    revised_used_fake = self._check_fake_api_usage(revised_code, missing_apis)
                    if not revised_used_fake and not missing_apis:
                        cand_exec = await self._maybe_run_qa_sandbox(
                            code=revised_code,
                            abstained=abstained,
                            missing_apis=missing_apis,
                            used_fake_api=revised_used_fake,
                            on_event=on_event,
                        )
                        if (
                            exec_result is None
                            or (cand_exec is not None and cand_exec.passed)
                            or not exec_result.passed
                        ):
                            code = revised_code
                            exec_result = cand_exec
                            used_fake_api = revised_used_fake
                        elif exec_result.passed and cand_exec is not None and not cand_exec.passed:
                            disagreements.append(_localized(lang, "critic_code_failed"))
            cr_ms = (time.perf_counter() - t_cr) * 1000.0
            await _emit_step(
                on_event,
                node="critic",
                label="Critic",
                status="done",
                ms=cr_ms,
                detail="Agreed" if agents_agree else "Disagreed",
            )
        else:
            await _emit_step(
                on_event,
                node="critic",
                label="Critic",
                status="skipped",
                detail=(
                    "Skipped in FAST mode"
                    if self.mode == VerificationMode.FAST
                    else "Skipped (abstained on missing API)"
                ),
            )

        if missing_apis and not used_fake_api:
            abstained = True
            if not _has_negative_explanation(answer):
                facts = "; ".join(r.detail for r in missing_apis)
                answer = f"{answer}\n\n[Runtime inspection] {facts}"

        return await self._finalize_with_events(
            on_event=on_event,
            lang=lang,
            answer=answer,
            code=code,
            self_tests=None,
            exec_result=exec_result,
            api_results=api_results,
            claims=claims,
            disagreements=disagreements,
            untested_areas=untested_areas,
            agents_agree=agents_agree,
            abstained=abstained,
            raw_confidences=raw_confidences,
            usages=usages,
        )

    async def _run_qa_debate(
        self,
        prompt: str,
        api_results: list[ApiCheckResult],
        claims: list[Claim],
        *,
        on_event: EventCallback | None = None,
    ) -> VerifiedResponse:
        await _emit_step(
            on_event,
            node="round1",
            label="Round 1 Debate",
            status="running",
            detail="Running Agent A & Agent B in parallel",
        )
        t_r1 = time.perf_counter()
        api_evidence_text = format_api_evidence(api_results)
        user_content = prompt if not api_evidence_text else f"{prompt}\n\n{api_evidence_text}"
        msgs = [
            Message(role="system", content=_QA_GENERATOR_PROMPT),
            Message(role="user", content=user_content),
        ]

        resp_a, resp_b = await asyncio.gather(
            self.generator_client.generate(
                msgs, temperature=self.temperature, json_mode=True, max_tokens=384
            ),
            self.critic_client.generate(
                msgs, temperature=self.temperature, json_mode=True, max_tokens=384
            ),
        )
        usages: list[UsageMetrics] = [resp_a.usage, resp_b.usage]

        ans_a, code_a, abs_a, conf_a, unt_a = _parse_qa_payload(resp_a.content)
        ans_b, code_b, abs_b, conf_b, unt_b = _parse_qa_payload(resp_b.content)

        missing_apis = [r for r in api_results if not r.exists or r.param_exists is False]
        used_fake_a = self._check_fake_api_usage(code_a, missing_apis)
        used_fake_b = self._check_fake_api_usage(code_b, missing_apis)

        agree = _qa_candidates_agree(
            ans_a=ans_a,
            abs_a=abs_a,
            used_fake_a=used_fake_a,
            ans_b=ans_b,
            abs_b=abs_b,
            used_fake_b=used_fake_b,
            api_results=api_results,
        )
        r1_ms = (time.perf_counter() - t_r1) * 1000.0
        await _emit_step(
            on_event,
            node="round1",
            label="Round 1 Debate",
            status="done",
            ms=r1_ms,
            detail="Agents agreed" if agree else "Agents disagreed",
        )

        lang = detect_prompt_language(prompt)
        untested_areas = _merge_unique(unt_a, unt_b)
        raw_confidences = [conf_a, conf_b]
        disagreements: list[str] = []

        if agree:
            answer = ans_b or ans_a
            if code_b and not used_fake_b:
                code = code_b
            elif code_a and not used_fake_a:
                code = code_a
            else:
                code = None
            abstained = abs_a and abs_b
            agents_agree = True
            await _emit_step(
                on_event,
                node="referee",
                label="Referee",
                status="skipped",
                detail="Round 1 consensus reached",
            )
        else:
            await _emit_step(
                on_event,
                node="referee",
                label="Referee",
                status="running",
                detail="Resolving Round 1 disagreement",
            )
            t_ref = time.perf_counter()
            referee_prompt = self._build_qa_debate_prompt(
                prompt=prompt,
                api_evidence_text=api_evidence_text,
                ans_a=ans_a,
                abs_a=abs_a,
                conf_a=conf_a,
                ans_b=ans_b,
                abs_b=abs_b,
                conf_b=conf_b,
            )
            ref_resp = await self.referee_client.generate(
                [
                    Message(role="system", content=_QA_DEBATE_REFEREE_PROMPT),
                    Message(role="user", content=referee_prompt),
                ],
                temperature=self.temperature,
                json_mode=True,
                max_tokens=384,
            )
            usages.append(ref_resp.usage)

            ref_data = _extract_json_dict(ref_resp.content)
            answer = ans_b or ans_a
            if code_b and not used_fake_b:
                code = code_b
            elif code_a and not used_fake_a:
                code = code_a
            else:
                code = None
            abstained = abs_a or abs_b
            resolved = False

            if ref_data is not None:
                resolved = bool(ref_data.get("resolved", False))
                disagreements = _str_list(ref_data.get("disagreements"))
                final_ans = _str_or_none(ref_data.get("final_answer"))
                if final_ans and len(final_ans) >= 15:
                    answer = final_ans
                abstained = bool(ref_data.get("abstained", abstained))
                raw_confidences.append(
                    _clamp_score(ref_data.get("confidence_score"), default=0.5)
                )
                untested_areas = _merge_unique(
                    untested_areas, _str_list(ref_data.get("untested_areas"))
                )
                ref_raw_code = _str_or_none(ref_data.get("code"))
                ref_code: str | None = (
                    extract_python_code(ref_raw_code) or None if ref_raw_code else None
                )
                if ref_code is None and final_ans and not abstained:
                    ref_code = _extract_fenced_python_from_prose(final_ans)
                if ref_code:
                    code = ref_code

            if not disagreements:
                disagreements = [_localized(lang, "qa_round1_disagreed")]
            agents_agree = bool(api_results and resolved)
            ref_ms = (time.perf_counter() - t_ref) * 1000.0
            await _emit_step(
                on_event,
                node="referee",
                label="Referee",
                status="done",
                ms=ref_ms,
                detail="Resolved" if resolved else "Conflict preserved",
            )

        used_fake_final = self._check_fake_api_usage(code, missing_apis)
        if missing_apis and not used_fake_final:
            abstained = True
            if not _has_negative_explanation(answer):
                facts = "; ".join(r.detail for r in missing_apis)
                answer = f"{answer}\n\n[Runtime inspection] {facts}"

        exec_result = await self._maybe_run_qa_sandbox(
            code=code,
            abstained=abstained,
            missing_apis=missing_apis,
            used_fake_api=used_fake_final,
            on_event=on_event,
        )

        return await self._finalize_with_events(
            on_event=on_event,
            lang=lang,
            answer=answer,
            code=code,
            self_tests=None,
            exec_result=exec_result,
            api_results=api_results,
            claims=claims,
            disagreements=disagreements,
            untested_areas=untested_areas,
            agents_agree=agents_agree,
            abstained=abstained,
            raw_confidences=raw_confidences,
            usages=usages,
        )

    async def _maybe_run_qa_sandbox(
        self,
        *,
        code: str | None,
        abstained: bool,
        missing_apis: list[ApiCheckResult],
        used_fake_api: bool,
        on_event: EventCallback | None,
    ) -> ExecutionResult | None:
        if code and not abstained and not missing_apis and not used_fake_api:
            await _emit_step(
                on_event,
                node="sandbox",
                label="Sandbox",
                status="running",
                detail="Running Python snippet in sandbox",
            )
            t_sb = time.perf_counter()
            exec_result = await run_python_sandbox_async(
                code,
                "",
                timeout_seconds=self.sandbox_timeout,
            )
            sb_ms = (time.perf_counter() - t_sb) * 1000.0
            await _emit_step(
                on_event,
                node="sandbox",
                label="Sandbox",
                status="done" if exec_result.passed else "failed",
                ms=sb_ms,
                detail=(
                    "Code snippet executed cleanly"
                    if exec_result.passed
                    else f"Failed (exit={exec_result.exit_code})"
                ),
            )
            return exec_result

        await _emit_step(
            on_event,
            node="sandbox",
            label="Sandbox",
            status="skipped",
            detail="Q&A mode (no runnable code)",
        )
        return None

    async def _finalize_with_events(
        self,
        *,
        on_event: EventCallback | None,
        **kwargs: Any,
    ) -> VerifiedResponse:
        await _emit_step(
            on_event,
            node="calibrate",
            label="Calibrate",
            status="running",
            detail="Calibrating confidence",
        )
        t_cal = time.perf_counter()
        response = self._finalize_response(**kwargs)
        cal_ms = (time.perf_counter() - t_cal) * 1000.0
        await _emit_step(
            on_event,
            node="calibrate",
            label="Calibrate",
            status="done",
            ms=cal_ms,
            detail=f"{response.confidence.value} ({response.confidence_score:.2f})",
        )
        return response

    def _finalize_response(
        self,
        *,
        lang: Literal["vi", "en"] = "en",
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

        effective_has_tests = bool(self_tests) or _has_inline_asserts(code)

        no_tests_msg = _localized(lang, "no_self_tests")
        if not code and not api_results and not untested_areas:
            untested_areas.append(_localized(lang, "no_runtime_tool"))
        elif (
            code
            and not effective_has_tests
            and no_tests_msg not in untested_areas
        ):
            untested_areas.append(no_tests_msg)

        confidence_score, confidence = calibrate_confidence(
            has_code=bool(code),
            exec_result=exec_result,
            has_self_tests=effective_has_tests,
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

        response = VerifiedResponse(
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
        if self.calibrator is not None and not used_fake_api:
            cal_prob = round(
                min(max(float(self.calibrator.predict_proba(response)), 0.0), 1.0),
                4,
            )
            response.confidence_score = cal_prob
            response.verification_summary += f" [LearnedCalibrator p={cal_prob:.2f}]"
        return response

    @staticmethod
    def _pick_best_coding(
        *,
        code_a: str | None,
        tests_a: str | None,
        a_own: ExecutionResult | None,
        ans_a: str,
        code_b: str | None,
        tests_b: str | None,
        b_own: ExecutionResult | None,
        ans_b: str,
    ) -> tuple[str | None, str | None, ExecutionResult | None, str]:
        if b_own and b_own.passed:
            return code_b, tests_b, b_own, ans_b
        if a_own and a_own.passed:
            return code_a, tests_a, a_own, ans_a
        if code_b:
            return code_b, tests_b, b_own, ans_b
        return code_a, tests_a, a_own, ans_a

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
        sections.append(_language_instruction(prompt))
        return "\n\n".join(sections)

    @staticmethod
    def _build_coding_debate_prompt(
        *,
        prompt: str,
        code_a: str | None,
        tests_a: str | None,
        a_own: ExecutionResult | None,
        a_cross: ExecutionResult | None,
        code_b: str | None,
        tests_b: str | None,
        b_own: ExecutionResult | None,
        b_cross: ExecutionResult | None,
    ) -> str:
        def _fmt_exec(label: str, res: ExecutionResult | None) -> str:
            if res is None:
                return f"{label}: not run"
            err = f" | stderr: {res.stderr[:250]}" if res.stderr else ""
            return f"{label}: passed={res.passed} (exit={res.exit_code}){err}"

        return "\n\n".join(
            [
                f"Question:\n{prompt}",
                (
                    f"Agent A Code:\n```python\n{code_a or '# missing'}\n```\n"
                    f"Agent A Tests:\n```python\n{tests_a or '# none'}\n```\n"
                    f"{_fmt_exec('Agent A own tests', a_own)}\n"
                    f"{_fmt_exec('Agent A on B tests', a_cross)}"
                ),
                (
                    f"Agent B Code:\n```python\n{code_b or '# missing'}\n```\n"
                    f"Agent B Tests:\n```python\n{tests_b or '# none'}\n```\n"
                    f"{_fmt_exec('Agent B own tests', b_own)}\n"
                    f"{_fmt_exec('Agent B on A tests', b_cross)}"
                ),
                _language_instruction(prompt),
            ]
        )

    @staticmethod
    def _build_qa_debate_prompt(
        *,
        prompt: str,
        api_evidence_text: str,
        ans_a: str,
        abs_a: bool,
        conf_a: float,
        ans_b: str,
        abs_b: bool,
        conf_b: float,
    ) -> str:
        sections = [f"Question:\n{prompt}"]
        if api_evidence_text:
            sections.append(api_evidence_text)
        sections.append(f"Agent A Answer (abstained={abs_a}, conf={conf_a:.2f}):\n{ans_a}")
        sections.append(f"Agent B Answer (abstained={abs_b}, conf={conf_b:.2f}):\n{ans_b}")
        sections.append(_language_instruction(prompt))
        return "\n\n".join(sections)
