"""Subprocess-isolated Python sandbox for executing generated code and tests."""

import asyncio
import re
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from pathlib import Path

from verified_ai.schemas import ExecutionResult

_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_MAX_OUTPUT_CHARS = 10_000


def extract_python_code(text: str) -> str:
    """Extract Python code from the first Markdown fenced block, or return stripped text."""
    match = _CODE_FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    return text.strip()


def _truncate(text: str, limit: int = _MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n...[truncated]"


def run_python_sandbox(
    code: str,
    test_code: str = "",
    *,
    timeout_seconds: float = 10.0,
    untested_areas: list[str] | None = None,
) -> ExecutionResult:
    """Execute Python code + test assertions inside an isolated child subprocess.

    Uses a temporary directory and Python's `-I` (isolated) flag so untrusted code
    cannot hang the parent process or inherit ambient PYTHONPATH/user-site state.
    """
    combined_script = f"{code.rstrip()}\n\n{test_code.rstrip()}\n"
    start = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="verified_ai_sandbox_") as tmpdir:
        script_path = Path(tmpdir) / "run_check.py"
        script_path.write_text(combined_script, encoding="utf-8")

        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            duration_ms = (time.perf_counter() - start) * 1000.0
            stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            return ExecutionResult(
                passed=False,
                exit_code=-1,
                stdout=_truncate(stdout),
                stderr=f"Execution timed out after {timeout_seconds}s.",
                duration_ms=duration_ms,
                untested_areas=list(untested_areas or []),
            )

    duration_ms = (time.perf_counter() - start) * 1000.0
    return ExecutionResult(
        passed=(proc.returncode == 0),
        exit_code=proc.returncode,
        stdout=_truncate(proc.stdout),
        stderr=_truncate(proc.stderr),
        duration_ms=duration_ms,
        untested_areas=list(untested_areas or []),
    )


async def run_python_sandbox_async(
    code: str,
    test_code: str = "",
    *,
    timeout_seconds: float = 10.0,
    untested_areas: list[str] | None = None,
) -> ExecutionResult:
    """Asynchronously execute Python code + assertions in an isolated child subprocess.

    Unlike `run_python_sandbox`, this never blocks the asyncio event loop and kills
    the child process cleanly on both timeouts and asyncio task cancellation.
    """
    combined_script = f"{code.rstrip()}\n\n{test_code.rstrip()}\n"
    start = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="verified_ai_sandbox_") as tmpdir:
        script_path = Path(tmpdir) / "run_check.py"
        script_path.write_text(combined_script, encoding="utf-8")

        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            str(script_path),
            cwd=tmpdir,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=timeout_seconds
            )
        except TimeoutError:
            with suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()
            duration_ms = (time.perf_counter() - start) * 1000.0
            return ExecutionResult(
                passed=False,
                exit_code=-1,
                stdout="",
                stderr=f"Execution timed out after {timeout_seconds}s.",
                duration_ms=duration_ms,
                untested_areas=list(untested_areas or []),
            )
        except asyncio.CancelledError:
            with suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()
            raise

    duration_ms = (time.perf_counter() - start) * 1000.0
    exit_code = int(proc.returncode) if proc.returncode is not None else -1
    return ExecutionResult(
        passed=(exit_code == 0),
        exit_code=exit_code,
        stdout=_truncate(stdout_b.decode("utf-8", errors="replace")),
        stderr=_truncate(stderr_b.decode("utf-8", errors="replace")),
        duration_ms=duration_ms,
        untested_areas=list(untested_areas or []),
    )
