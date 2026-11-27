"""Offline unit tests for MultiAgentConsensus and evidence-weighted calibration."""

import asyncio
import json

from verified_ai.agents import MultiAgentConsensus, calibrate_confidence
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
