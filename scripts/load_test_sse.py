"""Lightweight Tier-A SSE load test against a real local Uvicorn server (no GPU/Ollama)."""

from __future__ import annotations

import asyncio
import json
import math
import socket
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import uvicorn

from verified_ai.llm import LLMResponse, Message
from verified_ai.schemas import UsageMetrics
from verified_ai.web import create_app


class _SimulatedLLMClient:
    """Async fake LLM client with configurable delay to simulate inference latency."""

    def __init__(self, model_name: str, *, latency_seconds: float = 0.12) -> None:
        self.model_name = model_name
        self.latency_seconds = latency_seconds

    async def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        json_mode: bool = False,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        del temperature, max_tokens
        await asyncio.sleep(self.latency_seconds)

        system_text = messages[0].content if messages else ""
        user_text = messages[-1].content if messages else ""

        if json_mode:
            payload = json.dumps(
                {
                    "answer": f"[{self.model_name}] Checked response for: {user_text[:40]}",
                    "code": None,
                    "abstained": False,
                    "confidence_score": 0.9,
                    "untested_areas": [],
                }
            )
        elif "Critic" in system_text or "Referee" in system_text:
            payload = "Agrees: yes\nAll edge cases look solid."
        elif "SLOW_SANDBOX" in user_text:
            payload = (
                "```python\n"
                "import time\n\n"
                "def add(a: int, b: int) -> int:\n"
                "    time.sleep(2.0)\n"
                "    return a + b\n"
                "```\n\n"
                "```tests\n"
                "assert add(2, 3) == 5\n"
                "```"
            )
        else:
            payload = (
                "```python\n"
                "def add(a: int, b: int) -> int:\n"
                "    return a + b\n"
                "```\n\n"
                "```tests\n"
                "assert add(2, 3) == 5\n"
                "assert add(-1, 1) == 0\n"
                "```"
            )

        return LLMResponse(
            content=payload,
            usage=UsageMetrics(
                model=self.model_name,
                prompt_tokens=30,
                completion_tokens=20,
                latency_ms=self.latency_seconds * 1000.0,
                estimated_cost_usd=0.0,
            ),
            finish_reason="stop",
        )


@dataclass
class StreamOutcome:
    """Metrics captured for a single SSE client call."""

    status_code: int
    ttfb_ms: float | None
    total_ms: float
    saw_queue_step: bool
    saw_result: bool
    saw_error: bool
    aborted: bool = False


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile from a non-empty list of floats."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _start_server(
    *,
    feedback_path: Path,
    latency_seconds: float = 0.12,
    max_concurrent: int = 4,
    max_queued: int = 16,
) -> tuple[uvicorn.Server, threading.Thread, str, list[BaseException]]:
    port = _find_free_port()
    app = create_app(
        client_factory=lambda model: _SimulatedLLMClient(model, latency_seconds=latency_seconds),
        feedback_path=feedback_path,
        max_concurrent_requests=max_concurrent,
        max_queued_requests=max_queued,
        rate_limit_per_minute=0,
    )
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None
    errors: list[BaseException] = []

    def _run() -> None:
        try:
            asyncio.run(server.serve())
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{port}", errors


async def _wait_for_server(
    client: httpx.AsyncClient, errors: list[BaseException]
) -> None:
    last_err: str = "no attempts"
    for _ in range(80):
        if errors:
            raise RuntimeError(f"Uvicorn server thread crashed: {errors[0]!r}") from errors[0]
        try:
            resp = await client.get("/api/health", timeout=3.0)
            if resp.status_code == 200:
                return
            last_err = f"status={resp.status_code} body={resp.text[:120]}"
        except httpx.HTTPError as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        await asyncio.sleep(0.05)
    raise RuntimeError(f"Uvicorn test server failed to become healthy in time ({last_err}).")


async def _run_sse_client(
    client: httpx.AsyncClient,
    *,
    prompt: str,
    mode: str,
    abort_after_seconds: float | None = None,
) -> StreamOutcome:
    t0 = time.perf_counter()
    ttfb_ms: float | None = None
    saw_queue_step = False
    saw_result = False
    saw_error = False
    aborted = False

    payload = {
        "prompt": prompt,
        "mode": mode,
        "model": "qwen2.5:3b",
        "critic_model": "gemma3:4b",
    }

    async def _consume(resp: httpx.Response) -> None:
        nonlocal ttfb_ms, saw_queue_step, saw_result, saw_error
        event_name = "message"
        data_lines: list[str] = []
        async for line in resp.aiter_lines():
            if not line:
                if data_lines:
                    if ttfb_ms is None:
                        ttfb_ms = (time.perf_counter() - t0) * 1000.0
                    raw_data = "\n".join(data_lines)
                    try:
                        parsed = json.loads(raw_data)
                    except json.JSONDecodeError:
                        parsed = {}
                    if event_name == "step" and isinstance(parsed, dict):
                        if parsed.get("node") == "queue":
                            saw_queue_step = True
                    elif event_name == "result":
                        saw_result = True
                    elif event_name == "error":
                        saw_error = True
                event_name = "message"
                data_lines = []
                continue
            if line.startswith(":"):
                if ttfb_ms is None:
                    ttfb_ms = (time.perf_counter() - t0) * 1000.0
                continue
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())

    async with client.stream("POST", "/api/ask/stream", json=payload, timeout=30.0) as resp:
        if resp.status_code != 200:
            await resp.aread()
            return StreamOutcome(
                status_code=resp.status_code,
                ttfb_ms=None,
                total_ms=(time.perf_counter() - t0) * 1000.0,
                saw_queue_step=False,
                saw_result=False,
                saw_error=False,
            )

        if abort_after_seconds is not None:
            try:
                async with asyncio.timeout(abort_after_seconds):
                    await _consume(resp)
            except TimeoutError:
                aborted = True
        else:
            await _consume(resp)

    return StreamOutcome(
        status_code=200,
        ttfb_ms=ttfb_ms,
        total_ms=(time.perf_counter() - t0) * 1000.0,
        saw_queue_step=saw_queue_step,
        saw_result=saw_result,
        saw_error=saw_error,
        aborted=aborted,
    )


async def _scenario_normal_burst(client: httpx.AsyncClient) -> None:
    print("\n=== Scenario 1: Normal Burst (20 concurrent deep SSE, limit=4+16) ===")
    health_latencies: list[float] = []
    stop_ping = asyncio.Event()

    async def _ping_health() -> None:
        while not stop_ping.is_set():
            t0 = time.perf_counter()
            resp = await client.get("/api/health", timeout=2.0)
            if resp.status_code == 200:
                health_latencies.append((time.perf_counter() - t0) * 1000.0)
            await asyncio.sleep(0.05)

    pinger = asyncio.create_task(_ping_health())
    t_start = time.perf_counter()
    outcomes = await asyncio.gather(
        *[
            _run_sse_client(
                client,
                prompt=f"Write a Python function add(a, b) #{i}",
                mode="deep",
            )
            for i in range(20)
        ]
    )
    wall_ms = (time.perf_counter() - t_start) * 1000.0
    stop_ping.set()
    await pinger

    ok_runs = [o for o in outcomes if o.status_code == 200 and o.saw_result]
    queued_runs = [o for o in outcomes if o.saw_queue_step]
    ttfbs = [o.ttfb_ms for o in ok_runs if o.ttfb_ms is not None]
    totals = [o.total_ms for o in ok_runs]
    health = (await client.get("/api/health", timeout=2.0)).json()

    print(
        f"wall={wall_ms:.1f}ms | 200_ok={len(ok_runs)}/20 | "
        f"429={sum(o.status_code == 429 for o in outcomes)} | "
        f"queued_events={len(queued_runs)}"
    )
    print(
        f"TTFB ms: p50={percentile(ttfbs, 50):.1f}, p95={percentile(ttfbs, 95):.1f}, "
        f"max={max(ttfbs, default=0.0):.1f}"
    )
    print(
        f"E2E  ms: p50={percentile(totals, 50):.1f}, p95={percentile(totals, 95):.1f}, "
        f"max={max(totals, default=0.0):.1f}"
    )
    print(
        f"/api/health ping ms ({len(health_latencies)} samples): "
        f"p50={percentile(health_latencies, 50):.1f}, "
        f"p95={percentile(health_latencies, 95):.1f}, "
        f"max={max(health_latencies, default=0.0):.1f}"
    )
    print(
        f"post-run health: active={health['active_requests']}, queued={health['queued_requests']}"
    )


async def _scenario_overload_spike(client: httpx.AsyncClient) -> None:
    print("\n=== Scenario 2: Overload Spike (40 concurrent baseline SSE, limit=4+16=20) ===")
    t_start = time.perf_counter()
    outcomes = await asyncio.gather(
        *[
            _run_sse_client(
                client,
                prompt=f"Explain json.dumps #{i}",
                mode="baseline",
            )
            for i in range(40)
        ]
    )
    wall_ms = (time.perf_counter() - t_start) * 1000.0
    ok_runs = [o for o in outcomes if o.status_code == 200 and o.saw_result]
    rejected_runs = [o for o in outcomes if o.status_code == 429]
    other_errs = [o for o in outcomes if o.status_code not in (200, 429) or o.saw_error]

    rej_ms = [o.total_ms for o in rejected_runs]
    ok_ms = [o.total_ms for o in ok_runs]
    health = (await client.get("/api/health", timeout=2.0)).json()

    print(
        f"wall={wall_ms:.1f}ms | 200_ok={len(ok_runs)} | "
        f"429_rejected={len(rejected_runs)} | other_errors={len(other_errs)}"
    )
    print(
        f"429 fast-fail ms: p50={percentile(rej_ms, 50):.1f}, "
        f"p95={percentile(rej_ms, 95):.1f}, max={max(rej_ms, default=0.0):.1f}"
    )
    print(
        f"200 E2E ms:       p50={percentile(ok_ms, 50):.1f}, "
        f"p95={percentile(ok_ms, 95):.1f}, max={max(ok_ms, default=0.0):.1f}"
    )
    print(
        f"post-run health: active={health['active_requests']}, queued={health['queued_requests']}"
    )


async def _scenario_disconnect_churn(client: httpx.AsyncClient) -> None:
    print("\n=== Scenario 3: Mid-Stream Disconnect (4 abort@0.25s + 4 complete, SLOW_SANDBOX) ===")
    tasks: list[asyncio.Task[StreamOutcome]] = []
    for i in range(4):
        tasks.append(
            asyncio.create_task(
                _run_sse_client(
                    client,
                    prompt=f"Write a Python function slow_{i}() SLOW_SANDBOX",
                    mode="standard",
                    abort_after_seconds=0.25,
                )
            )
        )
    for i in range(4, 8):
        tasks.append(
            asyncio.create_task(
                _run_sse_client(
                    client,
                    prompt=f"Write a Python function ok_{i}() SLOW_SANDBOX",
                    mode="standard",
                )
            )
        )

    outcomes = await asyncio.gather(*tasks)
    aborted_runs = outcomes[:4]
    healthy_runs = outcomes[4:]

    # Measure how long until all server limiter slots return to 0 after clients finish.
    t_poll = time.perf_counter()
    cleaned_ms: float | None = None
    health: dict[str, object] = {}
    for _ in range(100):
        health = (await client.get("/api/health", timeout=2.0)).json()
        if health["active_requests"] == 0 and health["queued_requests"] == 0:
            cleaned_ms = (time.perf_counter() - t_poll) * 1000.0
            break
        await asyncio.sleep(0.05)

    print(
        f"aborted_clients={sum(o.aborted for o in aborted_runs)}/4 | "
        f"healthy_200_ok={sum(o.status_code == 200 and o.saw_result for o in healthy_runs)}/4 | "
        f"slot_drain_after_done={cleaned_ms if cleaned_ms is not None else 'LEAKED'}ms"
    )
    print(
        f"healthy E2E ms: min={min((o.total_ms for o in healthy_runs), default=0.0):.1f}, "
        f"max={max((o.total_ms for o in healthy_runs), default=0.0):.1f}"
    )
    print(
        f"post-run health: active={health.get('active_requests')}, "
        f"queued={health.get('queued_requests')}"
    )


async def main() -> None:
    with tempfile.TemporaryDirectory(prefix="verified_ai_loadtest_") as tmpdir:
        feedback_path = Path(tmpdir) / "feedback.jsonl"
        server, thread, base_url, errors = _start_server(
            feedback_path=feedback_path,
            latency_seconds=0.12,
            max_concurrent=4,
            max_queued=16,
        )
        try:
            async with httpx.AsyncClient(
                base_url=base_url,
                trust_env=False,
                limits=httpx.Limits(max_connections=100, max_keepalive_connections=50),
            ) as client:
                await _wait_for_server(client, errors)
                await _scenario_normal_burst(client)
                await _scenario_overload_spike(client)
                await _scenario_disconnect_churn(client)
        finally:
            server.should_exit = True
            thread.join(timeout=5.0)


if __name__ == "__main__":
    asyncio.run(main())
