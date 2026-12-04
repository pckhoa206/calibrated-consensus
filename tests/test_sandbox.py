"""Unit tests for the subprocess-isolated Python execution sandbox."""

import asyncio
import time
from contextlib import suppress

import pytest

from verified_ai.tools import (
    extract_python_code,
    run_python_sandbox,
    run_python_sandbox_async,
)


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


def test_sandbox_async_passes_and_timeout() -> None:
    """run_python_sandbox_async should pass valid assertions and kill infinite loops."""

    async def _run() -> None:
        ok = await run_python_sandbox_async(
            "def mul(a: int, b: int) -> int:\n    return a * b\n",
            "import pytest\nassert mul(3, 4) == 12\n",
            timeout_seconds=5.0,
        )
        assert ok.passed is True
        assert ok.exit_code == 0

        timed_out = await run_python_sandbox_async(
            "while True:\n    pass\n", timeout_seconds=0.3
        )
        assert timed_out.passed is False
        assert timed_out.exit_code == -1
        assert "timed out" in timed_out.stderr.lower()

    asyncio.run(_run())


def test_sandbox_async_does_not_block_event_loop() -> None:
    """Concurrent asyncio tasks must keep ticking while run_python_sandbox_async runs."""

    async def _run() -> None:
        ticks = 0
        stop = False

        async def _ticker() -> None:
            nonlocal ticks
            while not stop:
                await asyncio.sleep(0.03)
                ticks += 1

        ticker_task = asyncio.create_task(_ticker())
        res = await run_python_sandbox_async(
            "import time\ntime.sleep(0.25)\nprint('done')\n",
            timeout_seconds=5.0,
        )
        stop = True
        await ticker_task
        assert res.passed is True
        assert ticks >= 3

    asyncio.run(_run())


def test_sandbox_async_cancellation_kills_child_promptly() -> None:
    """Cancelling run_python_sandbox_async must kill the child process cleanly."""

    async def _run() -> None:
        task = asyncio.create_task(
            run_python_sandbox_async(
                "import time\ntime.sleep(10)\n",
                timeout_seconds=10.0,
            )
        )
        await asyncio.sleep(0.1)
        t0 = time.perf_counter()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        elapsed = time.perf_counter() - t0
        assert elapsed < 1.5
        with suppress(asyncio.CancelledError):
            await task

    asyncio.run(_run())


def test_sandbox_sanitizes_host_environment_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Untrusted sandbox code must NOT see host env vars like GEMINI_API_KEY."""
    monkeypatch.setenv("GEMINI_API_KEY", "super-secret-gemini-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "super-secret-openrouter-key")

    probe = (
        "import os\n"
        "assert 'GEMINI_API_KEY' not in os.environ\n"
        "assert 'OPENROUTER_API_KEY' not in os.environ\n"
        "assert os.environ.get('PYTHONNOUSERSITE') == '1'\n"
        "assert os.environ.get('PYTHONDONTWRITEBYTECODE') == '1'\n"
        "print('env-clean')\n"
    )

    sync_res = run_python_sandbox(probe, timeout_seconds=5.0, memory_limit_mb=256)
    assert sync_res.passed is True
    assert "env-clean" in sync_res.stdout
    assert "super-secret" not in sync_res.stdout

    async_res = asyncio.run(
        run_python_sandbox_async(
            probe, timeout_seconds=5.0, memory_limit_mb=256, cpu_limit_seconds=4
        )
    )
    assert async_res.passed is True
    assert "env-clean" in async_res.stdout


def test_sandbox_enforces_file_size_limit_on_posix() -> None:
    """RLIMIT_FSIZE (16 MiB) should block untrusted code from filling disk."""
    code = (
        "with open('big.bin', 'wb') as fp:\n"
        "    fp.write(b'x' * (24 * 1024 * 1024))\n"
    )
    res = run_python_sandbox(code, timeout_seconds=5.0)
    assert res.passed is False
    assert res.exit_code != 0


def test_extract_python_code_handles_tags_skips_non_python_and_unclosed() -> None:
    """extract_python_code must support py/python3/py3, skip non-Python fences, and handle unclosed."""
    for tag in ("python", "python3", "py", "py3"):
        md = f"Install first:\n```bash\npip install demo\n```\n```{tag}\nx = 42\nprint(x)\n```"
        assert extract_python_code(md) == "x = 42\nprint(x)"

    # Explicit Python fence is preferred over an earlier unlabeled fence
    mixed = "```\nnot python\n```\n```py\ndef ok():\n    return True\n```"
    assert extract_python_code(mixed) == "def ok():\n    return True"

    # Unclosed Python fence (even after a closed non-Python fence) is extracted cleanly
    unclosed = "```json\n{\"a\": 1}\n```\n```python3\ndef f(n):\n    return n * 2"
    assert extract_python_code(unclosed) == "def f(n):\n    return n * 2"

    # Only non-Python fences -> returns empty string rather than non-Python content
    for non_py in ("json", "text", "txt", "bash", "sh", "yaml", "sql", "console", "output"):
        only_non_py = f"```{non_py}\nsome non-python content\n```"
        assert extract_python_code(only_non_py) == ""
