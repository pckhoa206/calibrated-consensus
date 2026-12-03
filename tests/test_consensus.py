"""Offline unit tests for MultiAgentConsensus and evidence-weighted calibration."""

import asyncio
import json

from verified_ai.agents import MultiAgentConsensus, calibrate_confidence
from verified_ai.agents.consensus import extract_code_and_tests
from verified_ai.eval import Difficulty, EvalCase, EvalCategory, Language, score_case
from verified_ai.llm import LLMResponse, Message
from verified_ai.schemas import ConfidenceLevel, UsageMetrics, VerificationMode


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
