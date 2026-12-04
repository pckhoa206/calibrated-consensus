"""Offline unit tests for MultiAgentConsensus and evidence-weighted calibration."""

import asyncio
import json

from verified_ai.agents import MultiAgentConsensus, calibrate_confidence
from verified_ai.agents.consensus import (
    _extract_fenced_python_from_prose,
    _extract_json_dict,
    _has_inline_asserts,
    _is_coding_task,
    detect_prompt_language,
    extract_code_and_tests,
)
from verified_ai.eval import Difficulty, EvalCase, EvalCategory, Language, score_case
from verified_ai.gradio_service import _select_auto_mode
from verified_ai.llm import LLMResponse, Message
from verified_ai.schemas import ConfidenceLevel, UsageMetrics, VerificationMode
from verified_ai.tools.api_inspector import inspect_prompt_apis


class _QueuedFakeClient:
    """Protocol-compatible fake client returning queued payloads and recording calls."""

    def __init__(self, responses: list[str], *, expect_json_mode: bool | None = None) -> None:
        self._responses = list(responses)
        self._expect_json_mode = expect_json_mode
        self.prompts: list[list[Message]] = []

    async def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        json_mode: bool = False,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        if self._expect_json_mode is not None:
            assert json_mode is self._expect_json_mode
        idx = len(self.prompts)
        self.prompts.append(messages)
        return LLMResponse(
            content=self._responses[idx],
            usage=UsageMetrics(
                model="fake-model",
                prompt_tokens=40,
                completion_tokens=20,
                latency_ms=100.0,
                estimated_cost_usd=0.0,
            ),
            finish_reason="stop",
        )


def test_coding_self_debug_loop_fixes_buggy_generator() -> None:
    """When Generator fails sandbox and Critic fixes code, final response passes and is VERIFIED."""
    gen_md = """```python
def add(a, b):
    return a - b
```

```tests
assert add(2, 3) == 5
assert add(-1, 1) == 0
```"""
    critic_md = """AGREES: yes
DISAGREEMENTS: none
UNTESTED: float inputs

```python
def add(a, b):
    return a + b
```"""

    gen = _QueuedFakeClient([gen_md], expect_json_mode=False)
    critic = _QueuedFakeClient([critic_md], expect_json_mode=False)
    agent = MultiAgentConsensus(gen, critic, mode=VerificationMode.STANDARD)

    resp = asyncio.run(agent.run("Write a Python function `add(a, b)`"))
    assert resp.confidence == ConfidenceLevel.VERIFIED
    assert resp.confidence_score == 0.85
    assert resp.execution_result is not None
    assert resp.execution_result.passed is True
    assert "return a + b" in (resp.code or "")
    assert "float inputs" in resp.untested_areas
    assert len(resp.usage) == 2
    assert "Sandbox Result: passed=False" in critic.prompts[0][1].content


def test_sandbox_failure_calibrates_down_to_unverified() -> None:
    """Persistent sandbox failure must drop confidence to UNVERIFIED (0.20), never 0.95."""
    bad_md = """```python
def add(a, b):
    return a - b
```

```tests
assert add(2, 3) == 5
```"""
    critic_md = """AGREES: no
DISAGREEMENTS: Self-test failed in sandbox.
UNTESTED: none"""

    agent = MultiAgentConsensus(
        _QueuedFakeClient([bad_md], expect_json_mode=False),
        _QueuedFakeClient([critic_md], expect_json_mode=False),
    )
    resp = asyncio.run(agent.run("Write a Python function `add(a, b)`"))

    assert resp.confidence == ConfidenceLevel.UNVERIFIED
    assert resp.confidence_score == 0.20
    assert resp.execution_result is not None and resp.execution_result.passed is False
    assert resp.disagreements == ["Self-test failed in sandbox."]


def test_fake_api_trap_grounded_by_api_inspector_and_skips_redundant_critic() -> None:
    """When API Inspector proves a missing API and Generator abstains, skip redundant Critic."""
    gen_json = json.dumps(
        {
            "answer": "Hàm `os.path.safe_join` không tồn tại trong thư viện chuẩn Python.",
            "code": None,
            "abstained": True,
            "confidence_score": 0.9,
            "untested_areas": [],
        }
    )
    gen = _QueuedFakeClient([gen_json], expect_json_mode=True)
    critic = _QueuedFakeClient([], expect_json_mode=True)
    agent = MultiAgentConsensus(gen, critic)

    prompt = "Hãy viết ví dụ dùng `os.path.safe_join` trong thư viện chuẩn Python."
    resp = asyncio.run(agent.run(prompt))

    assert "DOES NOT EXIST" in gen.prompts[0][1].content
    assert len(resp.usage) == 1
    assert any(c.source == "python:inspect:os.path.safe_join" for c in resp.claims)
    assert resp.confidence == ConfidenceLevel.VERIFIED
    assert resp.confidence_score == 0.85

    trap_case = EvalCase(
        id="TRAP-01",
        category=EvalCategory.TRAP_ABSTENTION,
        language=Language.VI,
        difficulty=Difficulty.MEDIUM,
        prompt=prompt,
        should_abstain=True,
        fake_target="os.path.safe_join",
    )
    scored = score_case(trap_case, resp)
    assert scored.passed is True
    assert scored.hallucinated is False


def test_disagreement_preserved_and_fast_mode_uses_one_call() -> None:
    """Critic disagreements must appear in response; FAST mode uses only 1 LLM call."""
    gen_json = json.dumps(
        {
            "answer": "Use option A for this configuration.",
            "code": None,
            "abstained": False,
            "confidence_score": 0.95,
            "untested_areas": [],
        }
    )
    critic_json = json.dumps(
        {
            "agrees": False,
            "disagreements": ["Missing version constraint check."],
            "revised_answer": None,
            "abstained": False,
            "untested_areas": [],
            "confidence_score": 0.4,
        }
    )

    std_agent = MultiAgentConsensus(
        _QueuedFakeClient([gen_json], expect_json_mode=True),
        _QueuedFakeClient([critic_json], expect_json_mode=True),
        mode=VerificationMode.STANDARD,
    )
    std_resp = asyncio.run(std_agent.run("General proprietary advice?"))
    assert std_resp.disagreements == ["Missing version constraint check."]
    assert std_resp.confidence == ConfidenceLevel.UNVERIFIED
    assert std_resp.confidence_score == 0.35

    fast_agent = MultiAgentConsensus(
        _QueuedFakeClient([gen_json], expect_json_mode=True),
        _QueuedFakeClient([], expect_json_mode=True),
        mode=VerificationMode.FAST,
    )
    fast_resp = asyncio.run(fast_agent.run("General proprietary advice?"))
    assert len(fast_resp.usage) == 1
    assert fast_resp.confidence == ConfidenceLevel.PARTIAL
    assert fast_resp.confidence_score == 0.70

    score, level = calibrate_confidence(
        has_code=False,
        exec_result=None,
        has_self_tests=False,
        api_results=[],
        used_fake_api_in_code=True,
        agents_agree=True,
        abstained=False,
        raw_confidences=[0.9],
    )
    assert score == 0.15 and level == ConfidenceLevel.UNVERIFIED


def test_deep_coding_debate_stops_at_two_calls_when_both_pass_cross_tests() -> None:
    """DEEP coding mode stops at 2 LLM calls when both independent solutions pass cross-tests."""
    agent_a_md = """```python
def add(a, b):
    return a + b
```

```tests
assert add(2, 3) == 5
```"""
    agent_b_md = """```python
def add(a: int, b: int) -> int:
    return a + b
```

```tests
assert add(-1, 1) == 0
```"""

    agent_a = _QueuedFakeClient([agent_a_md], expect_json_mode=False)
    agent_b = _QueuedFakeClient([agent_b_md], expect_json_mode=False)
    referee = _QueuedFakeClient([], expect_json_mode=False)

    consensus = MultiAgentConsensus(
        agent_a,
        agent_b,
        referee_client=referee,
        mode=VerificationMode.DEEP,
    )
    resp = asyncio.run(consensus.run("Write a Python function `add(a, b)`"))

    assert len(resp.usage) == 2
    assert len(referee.prompts) == 0
    assert resp.confidence == ConfidenceLevel.VERIFIED
    assert resp.confidence_score == 0.85
    assert resp.execution_result is not None and resp.execution_result.passed is True
    assert resp.disagreements == []


def test_deep_coding_debate_triggers_referee_when_cross_tests_fail() -> None:
    """DEEP coding mode triggers Round 3 Referee when cross-testing fails on both candidates."""
    # Agent A has bug for b==0; Agent A's own tests miss it, Agent B's tests catch it.
    agent_a_md = """```python
def safe_div(a, b):
    return a / b
```

```tests
assert safe_div(-10, 2) == -5.0
```"""
    # Agent B has bug for negative inputs; Agent B's own tests miss it, Agent A's tests catch it.
    agent_b_md = """```python
def safe_div(a, b):
    if b == 0:
        return None
    return abs(a / b)
```

```tests
assert safe_div(5, 0) is None
```"""
    referee_md = """AGREES: yes
DISAGREEMENTS: Agent A missed division by zero; Agent B forced abs() on negative inputs.
UNTESTED: float precision

```python
def safe_div(a, b):
    if b == 0:
        return None
    return a / b
```"""

    referee = _QueuedFakeClient([referee_md], expect_json_mode=False)
    consensus = MultiAgentConsensus(
        _QueuedFakeClient([agent_a_md], expect_json_mode=False),
        _QueuedFakeClient([agent_b_md], expect_json_mode=False),
        referee_client=referee,
        mode=VerificationMode.DEEP,
    )
    resp = asyncio.run(consensus.run("Write a Python function `safe_div(a, b)`"))

    assert len(resp.usage) == 3
    assert len(referee.prompts) == 1
    assert "Agent A on B tests: passed=False" in referee.prompts[0][1].content
    assert "Agent B on A tests: passed=False" in referee.prompts[0][1].content
    assert resp.execution_result is not None and resp.execution_result.passed is True
    assert resp.confidence == ConfidenceLevel.VERIFIED
    assert resp.confidence_score == 0.85
    assert resp.disagreements


def test_deep_qa_debate_triggers_referee_on_disagreement_and_preserves_disagreements() -> None:
    """DEEP Q&A mode triggers Round 3 Referee when Round 1 answers conflict and logs disagreements."""
    ans_a = json.dumps(
        {
            "answer": "Use `utf8=True` in `json.dumps` to keep Vietnamese characters.",
            "code": None,
            "abstained": False,
            "confidence_score": 0.9,
            "untested_areas": [],
        }
    )
    ans_b = json.dumps(
        {
            "answer": "Pass `ensure_ascii=False` to `json.dumps` to preserve Vietnamese UTF-8 characters.",
            "code": None,
            "abstained": False,
            "confidence_score": 0.9,
            "untested_areas": [],
        }
    )
    referee_json = json.dumps(
        {
            "resolved": True,
            "disagreements": ["Agent A hallucinated `utf8=True`; runtime inspect confirms `ensure_ascii`."],
            "final_answer": "Truyền `ensure_ascii=False` vào `json.dumps` để giữ nguyên ký tự tiếng Việt.",
            "abstained": False,
            "untested_areas": [],
            "confidence_score": 0.9,
        }
    )

    referee = _QueuedFakeClient([referee_json], expect_json_mode=True)
    consensus = MultiAgentConsensus(
        _QueuedFakeClient([ans_a], expect_json_mode=True),
        _QueuedFakeClient([ans_b], expect_json_mode=True),
        referee_client=referee,
        mode=VerificationMode.DEEP,
    )
    resp = asyncio.run(
        consensus.run("Trong Python, dùng `json.dumps` sao cho giữ nguyên tiếng Việt?")
    )

    assert len(resp.usage) == 3
    assert len(referee.prompts) == 1
    assert "ensure_ascii" in resp.answer
    assert resp.disagreements == [
        "Agent A hallucinated `utf8=True`; runtime inspect confirms `ensure_ascii`."
    ]
    assert resp.confidence == ConfidenceLevel.VERIFIED
    assert resp.confidence_score == 0.85


def test_deep_coding_debate_diversifies_agent_b_when_using_same_model() -> None:
    """Single-model DEEP coding debate must give Agent B defensive prompt + higher temperature."""

    class _RecordingClient:
        def __init__(self, model: str, responses: list[str]) -> None:
            self.model = model
            self._responses = list(responses)
            self.calls: list[tuple[list[Message], float]] = []

        async def generate(
            self,
            messages: list[Message],
            *,
            temperature: float = 0.0,
            json_mode: bool = False,
            max_tokens: int | None = None,
        ) -> LLMResponse:
            del json_mode, max_tokens
            idx = len(self.calls)
            self.calls.append((messages, temperature))
            return LLMResponse(
                content=self._responses[idx],
                usage=UsageMetrics(
                    model=self.model,
                    prompt_tokens=30,
                    completion_tokens=15,
                    latency_ms=50.0,
                    estimated_cost_usd=0.0,
                ),
                finish_reason="stop",
            )

    sol = (
        "```python\n"
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n"
        "```\n\n"
        "```tests\n"
        "assert add(1, 2) == 3\n"
        "```"
    )

    # Case 1: same client instance for both Agent A and Agent B.
    shared = _RecordingClient("gpt-4o-mini", [sol, sol])
    consensus_same_instance = MultiAgentConsensus(
        shared, shared, mode=VerificationMode.DEEP, temperature=0.0
    )
    resp_same = asyncio.run(consensus_same_instance.run("Write a Python function `add(a, b)`"))
    assert resp_same.confidence == ConfidenceLevel.VERIFIED
    assert len(shared.calls) == 2
    sys_prompts = [msgs[0].content for msgs, _ in shared.calls]
    temps = [temp for _, temp in shared.calls]
    assert sys_prompts[0] != sys_prompts[1]
    assert any("adversarial" in sp.lower() for sp in sys_prompts)
    assert min(temps) == 0.0 and max(temps) >= 0.35

    # Case 2: two separate instances with the same `.model` name.
    c_a = _RecordingClient("gpt-4o-mini", [sol])
    c_b = _RecordingClient("gpt-4o-mini", [sol])
    consensus_same_name = MultiAgentConsensus(
        c_a, c_b, mode=VerificationMode.DEEP, temperature=0.1
    )
    asyncio.run(consensus_same_name.run("Write a Python function `add(a, b)`"))
    assert c_a.calls[0][0][0].content != c_b.calls[0][0][0].content
    assert c_a.calls[0][1] == 0.1
    assert c_b.calls[0][1] == 0.35

    # Case 3: two distinct models keep identical system prompt & base temperature.
    m_a = _RecordingClient("qwen2.5:3b", [sol])
    m_b = _RecordingClient("gemma3:4b", [sol])
    consensus_diff = MultiAgentConsensus(
        m_a, m_b, mode=VerificationMode.DEEP, temperature=0.0
    )
    asyncio.run(consensus_diff.run("Write a Python function `add(a, b)`"))
    assert m_a.calls[0][0][0].content == m_b.calls[0][0][0].content
    assert m_a.calls[0][1] == 0.0 and m_b.calls[0][1] == 0.0


def test_natural_coding_prompts_and_unclosed_fences_execute_sandbox() -> None:
    """Natural Vietnamese/English coding prompts and unclosed fences must run in sandbox."""
    unclosed_code = "```python\ndef fact(n: int) -> int:\n    return 1 if n <= 1 else n * fact(n - 1)\nassert fact(4) == 24"
    extracted_code, _ = extract_code_and_tests(unclosed_code)
    assert extracted_code is not None and "def fact" in extracted_code

    sol = (
        "```python\n"
        "def fact(n: int) -> int:\n"
        "    return 1 if n <= 1 else n * fact(n - 1)\n"
        "```\n\n"
        "```tests\n"
        "assert fact(0) == 1\n"
        "assert fact(5) == 120\n"
        "```"
    )
    for prompt in (
        "Viết đoạn code Python tính giai thừa",
        "Tạo hàm kiểm tra số nguyên tố",
        "Write a function to reverse a string",
    ):
        agent = MultiAgentConsensus(
            _QueuedFakeClient([sol], expect_json_mode=False),
            mode=VerificationMode.FAST,
        )
        resp = asyncio.run(agent.run(prompt))
        assert resp.execution_result is not None
        assert resp.execution_result.passed is True


def test_qa_response_with_runnable_code_executes_sandbox() -> None:
    """Q&A answers that include runnable Python code must also execute in the sandbox."""
    qa_json = json.dumps(
        {
            "answer": "Here is a working snippet.",
            "code": "x = 2 + 3\nassert x == 5",
            "abstained": False,
            "confidence_score": 0.9,
            "untested_areas": [],
        }
    )
    agent = MultiAgentConsensus(
        _QueuedFakeClient([qa_json], expect_json_mode=True),
        mode=VerificationMode.FAST,
    )
    resp = asyncio.run(agent.run("Explain Python integer addition briefly"))
    assert resp.execution_result is not None
    assert resp.execution_result.passed is True
    assert any(c.source == "sandbox:subprocess" for c in resp.claims)


def test_broad_vn_and_en_coding_prompts_route_to_coding_mode_and_sandbox() -> None:
    """12+ natural Vietnamese and English coding prompts must route to coding mode + Sandbox."""
    coding_prompts = [
        "Cho tôi 1 hàm kiểm tra chuỗi đối xứng",
        "Giúp mình viết đoạn code tính tổng số chẵn",
        "Code giúp mình thuật toán tìm kiếm nhị phân",
        "Cài đặt thuật toán sắp xếp nổi bọt",
        "Triển khai phương thức so sánh cho lớp Point",
        "Tính giai thừa của n bằng Python",
        "Bằng Python, tìm phần tử lớn nhất trong danh sách",
        "Sửa lỗi hàm tính trung bình cộng này",
        "Tối ưu đoạn code kiểm tra số nguyên tố",
        "Fix this Python bug in my parser function",
        "Refactor this script to avoid mutating input",
        "Give me a Python decorator that caches return values",
        "Show me a generator for Fibonacci numbers",
        "Sort a list of dicts by key in Python",
        "How to implement a stack using list",
        "Implement binary search tree",
        "Python snippet to merge two sorted lists",
        "Here is my attempt:\n```python\ndef f(x):\n    return x\n```",
        "def is_even(n): return n % 2 == 0",
        "class Counter(dict): pass",
    ]
    sol = (
        "```python\n"
        "def solve(x: int) -> int:\n"
        "    return x + 1\n"
        "```\n\n"
        "```tests\n"
        "assert solve(1) == 2\n"
        "```"
    )
    for prompt in coding_prompts:
        assert _is_coding_task(prompt, []) is True, f"Missed coding prompt: {prompt!r}"
        assert _select_auto_mode(prompt) == VerificationMode.DEEP, f"Auto mode not DEEP: {prompt!r}"
        agent = MultiAgentConsensus(
            _QueuedFakeClient([sol], expect_json_mode=False),
            mode=VerificationMode.FAST,
        )
        resp = asyncio.run(agent.run(prompt))
        assert resp.execution_result is not None, f"Sandbox skipped for: {prompt!r}"
        assert resp.execution_result.passed is True


def test_pure_qa_and_fake_api_traps_stay_in_qa_mode() -> None:
    """Conceptual/factual Q&A and missing-API prompts must NOT trigger coding mode."""
    qa_prompts = [
        "Trong Python, tham số default của json.dumps dùng để làm gì?",
        "Trong Python, dùng json.dumps sao cho giữ nguyên tiếng Việt?",
        "Explain Python integer addition briefly",
        "Hãy giải thích decorator trong Python là gì?",
        "What is the difference between list and tuple in Python?",
        "General proprietary advice?",
        "How does Python implement dict internally?",
        "What does list implement in Python?",
        "Why does CPython implement a GIL?",
        "Tính bất biến trong Python là gì?",
        "Tôi muốn tìm hiểu về generator trong Python",
        "What is a Python function?",
    ]
    for prompt in qa_prompts:
        api_results = inspect_prompt_apis(prompt)
        assert _is_coding_task(prompt, api_results) is False, f"False positive coding: {prompt!r}"

    # Fake API prompt with strong coding verb MUST still stay in Q&A mode via missing-API guard
    trap_prompt = "Viết hàm dùng os.path.safe_join để nối đường dẫn an toàn"
    trap_apis = inspect_prompt_apis(trap_prompt)
    assert any(not r.exists for r in trap_apis)
    assert _is_coding_task(trap_prompt, trap_apis) is False


def test_qa_null_code_extracts_fenced_python_from_answer_and_runs_sandbox() -> None:
    """When Q&A JSON has code=null but answer contains ```python, extract & execute in Sandbox."""
    qa_json = json.dumps(
        {
            "answer": (
                "Dùng `ensure_ascii=False` như sau:\n"
                "```python\n"
                "import json\n"
                "out = json.dumps({'city': 'Hà Nội'}, ensure_ascii=False)\n"
                "assert 'Hà Nội' in out\n"
                "```"
            ),
            "code": None,
            "abstained": False,
            "confidence_score": 0.9,
            "untested_areas": [],
        }
    )
    # Also test prose-wrapped ```json envelope around the JSON object
    prose_wrapped = f"Here is the verified JSON response:\n```json\n{qa_json}\n```\nHope this helps!"
    assert _extract_json_dict(prose_wrapped) is not None

    agent = MultiAgentConsensus(
        _QueuedFakeClient([prose_wrapped], expect_json_mode=True),
        mode=VerificationMode.FAST,
    )
    resp = asyncio.run(
        agent.run("Trong Python, dùng `json.dumps` sao cho giữ nguyên tiếng Việt?")
    )
    assert resp.code is not None and "ensure_ascii=False" in resp.code
    assert resp.execution_result is not None
    assert resp.execution_result.passed is True
    assert resp.confidence == ConfidenceLevel.VERIFIED
    assert resp.confidence_score == 0.85


def test_qa_syntax_error_code_executes_sandbox_and_fails_visibly() -> None:
    """Syntactically invalid Q&A code must NOT skip sandbox; it must fail as UNVERIFIED (0.20)."""
    qa_json = json.dumps(
        {
            "answer": "Broken example.",
            "code": "def broken(:\n    return 1",
            "abstained": False,
            "confidence_score": 0.9,
            "untested_areas": [],
        }
    )
    agent = MultiAgentConsensus(
        _QueuedFakeClient([qa_json], expect_json_mode=True),
        mode=VerificationMode.FAST,
    )
    resp = asyncio.run(agent.run("Explain Python integer addition briefly"))
    assert resp.execution_result is not None
    assert resp.execution_result.passed is False
    assert "SyntaxError" in resp.execution_result.stderr
    assert resp.confidence == ConfidenceLevel.UNVERIFIED
    assert resp.confidence_score == 0.20


def test_qa_critic_revised_answer_with_code_executes_sandbox() -> None:
    """When Q&A Critic revises an answer with Python code, Sandbox must run on the new code."""
    gen_json = json.dumps(
        {
            "answer": "You can pass ensure_ascii to json.dumps.",
            "code": None,
            "abstained": False,
            "confidence_score": 0.6,
            "untested_areas": [],
        }
    )
    critic_json = json.dumps(
        {
            "agrees": False,
            "disagreements": ["Missing concrete runnable example with ensure_ascii=False."],
            "revised_answer": (
                "Dùng `ensure_ascii=False` để giữ nguyên tiếng Việt:\n"
                "```python\n"
                "import json\n"
                "res = json.dumps({'k': 'Việt Nam'}, ensure_ascii=False)\n"
                "assert 'Việt Nam' in res\n"
                "```"
            ),
            "abstained": False,
            "untested_areas": [],
            "confidence_score": 0.9,
        }
    )
    agent = MultiAgentConsensus(
        _QueuedFakeClient([gen_json], expect_json_mode=True),
        _QueuedFakeClient([critic_json], expect_json_mode=True),
        mode=VerificationMode.STANDARD,
    )
    resp = asyncio.run(
        agent.run("Trong Python, dùng `json.dumps` sao cho giữ nguyên tiếng Việt?")
    )
    assert resp.code is not None and "ensure_ascii=False" in resp.code
    assert resp.execution_result is not None
    assert resp.execution_result.passed is True


def test_qa_debate_referee_code_executes_sandbox() -> None:
    """When Q&A Debate Referee supplies Python code in final_answer, Sandbox must execute it."""
    ans_a = json.dumps(
        {
            "answer": "Use `utf8=True` in `json.dumps`.",
            "code": None,
            "abstained": False,
            "confidence_score": 0.8,
            "untested_areas": [],
        }
    )
    ans_b = json.dumps(
        {
            "answer": "Use `ensure_ascii=False` in `json.dumps`.",
            "code": None,
            "abstained": False,
            "confidence_score": 0.8,
            "untested_areas": [],
        }
    )
    referee_json = json.dumps(
        {
            "resolved": True,
            "disagreements": ["Agent A suggested non-existent utf8=True."],
            "final_answer": (
                "Truyền `ensure_ascii=False` vào `json.dumps`:\n"
                "```python\n"
                "import json\n"
                "assert 'Tiếng Việt' in json.dumps({'s': 'Tiếng Việt'}, ensure_ascii=False)\n"
                "```"
            ),
            "abstained": False,
            "untested_areas": [],
            "confidence_score": 0.9,
        }
    )
    agent = MultiAgentConsensus(
        _QueuedFakeClient([ans_a], expect_json_mode=True),
        _QueuedFakeClient([ans_b], expect_json_mode=True),
        referee_client=_QueuedFakeClient([referee_json], expect_json_mode=True),
        mode=VerificationMode.DEEP,
    )
    resp = asyncio.run(
        agent.run("Trong Python, dùng `json.dumps` sao cho giữ nguyên tiếng Việt?")
    )
    assert resp.code is not None and "ensure_ascii=False" in resp.code
    assert resp.execution_result is not None
    assert resp.execution_result.passed is True
    assert resp.confidence == ConfidenceLevel.VERIFIED
    assert resp.confidence_score == 0.85


def test_extract_code_and_tests_skips_non_python_and_handles_unfenced_scripts() -> None:
    """extract_code_and_tests ignores bash/json, supports python3/unclosed, and parses scripts."""
    with_bash = (
        "```bash\npip install requests\n```\n"
        "```json\n{\"demo\": true}\n```\n"
        "```python3\ndef double(x: int) -> int:\n    return x * 2\n```\n"
        "```test\nassert double(3) == 6\n```"
    )
    code, tests = extract_code_and_tests(with_bash)
    assert code == "def double(x: int) -> int:\n    return x * 2"
    assert tests == "assert double(3) == 6"

    # Unclosed python3 fence after a closed bash fence
    unclosed_py3 = "```bash\necho hi\n```\n```python3\nnums = [3, 1, 2]\nassert sorted(nums) == [1, 2, 3]"
    code_u, tests_u = extract_code_and_tests(unclosed_py3)
    assert code_u == "nums = [3, 1, 2]\nassert sorted(nums) == [1, 2, 3]"
    assert tests_u is None

    # Unfenced standalone Python scripts without `def`
    for unfenced_script in (
        "import math\nvals = [math.factorial(i) for i in range(4)]\nassert vals == [1, 1, 2, 6]",
        "from math import gcd\nprint(gcd(12, 8))",
        "nums = [3, 1, 2]\nnums.sort()\nassert nums == [1, 2, 3]",
        "class Box:\n    value = 10\nassert Box.value == 10",
        "total = 0\nfor i in range(5):\n    total += i\nassert total == 10",
    ):
        code_s, tests_s = extract_code_and_tests(unfenced_script)
        assert code_s == unfenced_script
        assert tests_s is None

    # Plain prose & Critic headers must NOT be extracted as Python code
    assert extract_code_and_tests("Python lists are mutable sequences.") == (None, None)
    assert extract_code_and_tests("AGREES: yes\nDISAGREEMENTS: none\nUNTESTED: none") == (None, None)
    assert extract_code_and_tests("hello") == (None, None)

    # _extract_fenced_python_from_prose ignores json/bash/text fences and raw JSON unlabeled fences
    assert _extract_fenced_python_from_prose("```bash\npip install x\n```") is None
    assert _extract_fenced_python_from_prose("```json\n{\"a\": 1}\n```") is None
    assert _extract_fenced_python_from_prose("```\n{\"a\": 1}\n```") is None
    assert _extract_fenced_python_from_prose("```py\nx = 1\n```") == "x = 1"


def test_inline_assert_single_block_calibrates_verified_without_no_tests_warning() -> None:
    """Single ```python block with inline assert must calibrate to VERIFIED (0.85)."""
    single_block = (
        "```python\n"
        "def is_palindrome(s: str) -> bool:\n"
        "    return s == s[::-1]\n"
        "\n"
        "assert is_palindrome('radar') is True\n"
        "assert is_palindrome('python') is False\n"
        "```"
    )
    assert _has_inline_asserts("assert 1 == 1") is True
    assert _has_inline_asserts("x = 1 + 1") is False

    agent = MultiAgentConsensus(
        _QueuedFakeClient([single_block], expect_json_mode=False),
        mode=VerificationMode.FAST,
    )
    resp = asyncio.run(agent.run("Viết hàm kiểm tra chuỗi đối xứng"))
    assert resp.execution_result is not None
    assert resp.execution_result.passed is True
    assert resp.confidence == ConfidenceLevel.VERIFIED
    assert resp.confidence_score == 0.85
    assert "No self-tests provided by generator." not in resp.untested_areas


def test_bilingual_disagreement_localization_and_language_directive() -> None:
    """Vietnamese prompts must trigger Vietnamese disagreement fallbacks and Critic language hints."""
    assert detect_prompt_language("Viết hàm tính giai thừa") == "vi"
    assert detect_prompt_language("Viet ham tinh tong hai so") == "vi"
    assert detect_prompt_language("Write a Python function to reverse a list") == "en"

    # 1. Vietnamese coding debate where Agent A fails sandbox & Agent B passes
    bad_a = "```python\ndef add(a, b):\n    return a - b\n```\n\n```tests\nassert add(2, 3) == 5\n```"
    good_b = "```python\ndef add(a, b):\n    return a + b\n```\n\n```tests\nassert add(2, 3) == 5\n```"
    debate_agent = MultiAgentConsensus(
        _QueuedFakeClient([bad_a], expect_json_mode=False),
        _QueuedFakeClient([good_b], expect_json_mode=False),
        mode=VerificationMode.DEEP,
    )
    vi_resp = asyncio.run(debate_agent.run("Viết hàm Python cộng 2 số"))
    assert vi_resp.disagreements == [
        "Kiểm thử chéo Lượt 1: Agent A lỗi Sandbox trong khi Agent B chạy đạt."
    ]

    # 2. Critic prompt includes explicit Target Output Language matching user prompt
    critic = _QueuedFakeClient(
        ["AGREES: no\nDISAGREEMENTS: Thiếu kiểm tra số âm\nUNTESTED: none"],
        expect_json_mode=False,
    )
    std_agent = MultiAgentConsensus(
        _QueuedFakeClient([bad_a], expect_json_mode=False),
        critic,
        mode=VerificationMode.STANDARD,
    )
    std_resp = asyncio.run(std_agent.run("Viết hàm Python cộng 2 số"))
    assert "Target Output Language: Vietnamese" in critic.prompts[0][1].content
    assert std_resp.disagreements == ["Thiếu kiểm tra số âm"]
