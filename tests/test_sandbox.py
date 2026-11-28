"""Unit tests for the subprocess-isolated Python execution sandbox."""

from verified_ai.tools import extract_python_code, run_python_sandbox


def test_extract_python_code_from_markdown() -> None:
    """extract_python_code should unwrap fenced python blocks and preserve plain code."""
    fenced = "Here is the function:\n```python\ndef add(a, b):\n    return a + b\n```\nDone."
    assert extract_python_code(fenced) == "def add(a, b):\n    return a + b"
    assert extract_python_code("def f():\n    return 1") == "def f():\n    return 1"


def test_sandbox_passes_valid_code_with_pytest_raises() -> None:
    """Valid code + test_code (including pytest.raises) should exit 0 and pass."""
    code = """
def divide(a: float, b: float) -> float:
    if b == 0:
        raise ValueError("division by zero")
    return a / b
"""
    test_code = """
import pytest
assert divide(10, 2) == 5.0
with pytest.raises(ValueError, match="zero"):
    divide(1, 0)
print("all ok")
"""
    result = run_python_sandbox(code, test_code, timeout_seconds=5.0)
    assert result.passed is True
    assert result.exit_code == 0
    assert "all ok" in result.stdout
    assert result.stderr == ""
    assert result.duration_ms > 0.0


def test_sandbox_captures_assertion_failure() -> None:
    """Buggy code failing an assertion must return passed=False with traceback in stderr."""
    code = "def add(a, b):\n    return a - b\n"
    test_code = "assert add(2, 3) == 5\n"
    result = run_python_sandbox(code, test_code, timeout_seconds=5.0)
    assert result.passed is False
    assert result.exit_code != 0
    assert "AssertionError" in result.stderr


def test_sandbox_kills_infinite_loop_on_timeout() -> None:
    """Infinite loops must be terminated cleanly after timeout_seconds."""
    code = "while True:\n    pass\n"
    result = run_python_sandbox(code, timeout_seconds=0.5)
    assert result.passed is False
    assert result.exit_code == -1
    assert "timed out" in result.stderr.lower()
