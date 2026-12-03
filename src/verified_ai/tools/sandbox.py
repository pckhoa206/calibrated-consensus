"""Subprocess-isolated Python sandbox for executing generated code and tests."""

import asyncio
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

from verified_ai.schemas import ExecutionResult

try:
    import resource as _resource
except ImportError:  # pragma: no cover - non-POSIX platforms
    _resource = None

_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_MAX_OUTPUT_CHARS = 10_000
_MAX_FSIZE_BYTES = 16 * 1024 * 1024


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


def _build_sandbox_env(tmpdir: str) -> dict[str, str]:
    """Return a minimal sanitized child environment so host secrets never leak."""
    return {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HOME": tmpdir,
        "TMPDIR": tmpdir,
    }


def _make_preexec_fn(
    *,
    timeout_seconds: float,
    memory_limit_mb: int | None,
    cpu_limit_seconds: int | None,
) -> Callable[[], None] | None:
    """Build a POSIX preexec_fn applying CPU, file-size, and (on Linux) memory rlimits."""
    if _resource is None:
        return None

    cpu_limit = (
        max(1, int(cpu_limit_seconds))
        if cpu_limit_seconds is not None
        else max(2, math.ceil(timeout_seconds) + 1)
    )
    mem_limit = (
        int(memory_limit_mb) * 1024 * 1024
        if (
            memory_limit_mb is not None
            and memory_limit_mb > 0
            and sys.platform.startswith("linux")
        )
        else None
    )

    def _apply_limits() -> None:
        assert _resource is not None

        def _set_limit(res_id: int, limit_val: int) -> None:
            with suppress(ValueError, OSError):
                _soft, hard = _resource.getrlimit(res_id)
                if hard != _resource.RLIM_INFINITY:
                    clamped = min(limit_val, hard)
                else:
                    clamped = limit_val
                _resource.setrlimit(res_id, (clamped, clamped))

        _set_limit(_resource.RLIMIT_CPU, cpu_limit)
        _set_limit(_resource.RLIMIT_FSIZE, _MAX_FSIZE_BYTES)
        if mem_limit is not None and hasattr(_resource, "RLIMIT_AS"):
            _set_limit(_resource.RLIMIT_AS, mem_limit)

    return _apply_limits


def run_python_sandbox(
    code: str,
    test_code: str = "",
    *,
    timeout_seconds: float = 10.0,
    untested_areas: list[str] | None = None,
    memory_limit_mb: int | None = 256,
    cpu_limit_seconds: int | None = None,
) -> ExecutionResult:
    """Execute Python code + test assertions inside an isolated child subprocess.

    Uses a temporary directory, a sanitized environment, POSIX resource limits, and
    Python's `-I` (isolated) flag so untrusted code cannot read host secrets, hang
    the parent process, or inherit ambient PYTHONPATH/user-site state.
    """
    combined_script = f"{code.rstrip()}\n\n{test_code.rstrip()}\n"
    start = time.perf_counter()
    preexec_fn = _make_preexec_fn(
        timeout_seconds=timeout_seconds,
        memory_limit_mb=memory_limit_mb,
        cpu_limit_seconds=cpu_limit_seconds,
    )
    extra_kwargs: dict[str, Any] = {"preexec_fn": preexec_fn} if preexec_fn is not None else {}

    with tempfile.TemporaryDirectory(prefix="verified_ai_sandbox_") as tmpdir:
        script_path = Path(tmpdir) / "run_check.py"
        script_path.write_text(combined_script, encoding="utf-8")

        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmpdir,
                env=_build_sandbox_env(tmpdir),
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
                **extra_kwargs,
            )
        except subprocess.TimeoutExpired as exc:
            duration_ms = (time.perf_counter() - start) * 1000.0
            stdout = (
                exc.stdout.decode("utf-8", errors="replace")
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or "")
            )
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
    memory_limit_mb: int | None = 256,
    cpu_limit_seconds: int | None = None,
) -> ExecutionResult:
    """Asynchronously execute Python code + assertions in an isolated child subprocess.

    Unlike `run_python_sandbox`, this never blocks the asyncio event loop and kills
    the child process cleanly on both timeouts and asyncio task cancellation.
    """
    combined_script = f"{code.rstrip()}\n\n{test_code.rstrip()}\n"
    start = time.perf_counter()
    preexec_fn = _make_preexec_fn(
        timeout_seconds=timeout_seconds,
        memory_limit_mb=memory_limit_mb,
        cpu_limit_seconds=cpu_limit_seconds,
    )
    extra_kwargs: dict[str, Any] = {"preexec_fn": preexec_fn} if preexec_fn is not None else {}

    with tempfile.TemporaryDirectory(prefix="verified_ai_sandbox_") as tmpdir:
        script_path = Path(tmpdir) / "run_check.py"
        script_path.write_text(combined_script, encoding="utf-8")

        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            str(script_path),
            cwd=tmpdir,
            env=_build_sandbox_env(tmpdir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            **extra_kwargs,
        )

        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=timeout_seconds
            )
        except (TimeoutError, asyncio.TimeoutError):  # noqa: UP041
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
