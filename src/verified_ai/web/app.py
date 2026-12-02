"""FastAPI application exposing verification, comparison, health, and feedback endpoints."""

import asyncio
import inspect
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from verified_ai.agents import MultiAgentConsensus, SingleAgentBaseline
from verified_ai.agents.consensus import EventCallback
from verified_ai.config import load_settings
from verified_ai.eval.calibrator import LearnedCalibrator
from verified_ai.llm import LLMClient, OllamaClient
from verified_ai.schemas import VerificationMode, VerifiedResponse

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_DEFAULT_FEEDBACK_PATH = Path("data/results/feedback.jsonl")
_HEARTBEAT_INTERVAL_SECONDS = 10.0

ClientFactory = Callable[[str], LLMClient]


class AskRequest(BaseModel):
    """Payload for a single verification run."""

    prompt: str = Field(min_length=1, max_length=12_000)
    mode: Literal["auto", "baseline", "fast", "standard", "deep"] = "deep"
    model: str = "qwen2.5:3b"
    critic_model: str | None = "gemma3:4b"


class CompareRequest(BaseModel):
    """Payload for side-by-side Baseline vs. Multi-Agent Consensus comparison (FR-15)."""

    prompt: str = Field(min_length=1, max_length=12_000)
    model: str = "qwen2.5:3b"
    critic_model: str | None = "gemma3:4b"
    verification_mode: Literal["fast", "standard", "deep"] = "deep"


class CompareResponse(BaseModel):
    """Side-by-side comparison payload."""

    baseline: VerifiedResponse
    verified: VerifiedResponse


class FeedbackRequest(BaseModel):
    """User error-report payload (FR-09)."""

    prompt: str = Field(min_length=1, max_length=12_000)
    mode: str
    model: str
    reason: str = Field(min_length=1, max_length=2_000)
    answer_preview: str = ""


def _build_default_client_factory(
    base_url: str,
    get_http_client: Callable[[], httpx.AsyncClient | None] | None = None,
) -> ClientFactory:
    def _factory(model_name: str) -> LLMClient:
        shared = get_http_client() if get_http_client is not None else None
        return OllamaClient(model=model_name, base_url=base_url, http_client=shared)

    return _factory


class _ConcurrencyLimiter:
    """Bounded async slot + queue limiter to protect local/GPU inference."""

    def __init__(self, *, max_concurrent: int, max_queued: int) -> None:
        self.max_concurrent = max(1, max_concurrent)
        self.max_queued = max(0, max_queued)
        self._semaphore = asyncio.Semaphore(self.max_concurrent)
        self.active = 0
        self.queued = 0

    def try_reserve(self) -> bool:
        if self.active + self.queued >= self.max_concurrent + self.max_queued:
            return False
        self.queued += 1
        return True

    def cancel_reservation(self) -> None:
        self.queued = max(0, self.queued - 1)

    @asynccontextmanager
    async def acquire_reserved(
        self,
        *,
        on_wait: Callable[[int], Awaitable[None]] | None = None,
        on_ready: Callable[[float], Awaitable[None]] | None = None,
    ) -> AsyncIterator[None]:
        waited = self._semaphore.locked() or self.active >= self.max_concurrent
        acquired = False
        counted_in_queue = True
        t_wait = time.perf_counter() if waited else 0.0
        try:
            if waited and on_wait is not None:
                await on_wait(self.queued)
            await self._semaphore.acquire()
            acquired = True
            self.queued = max(0, self.queued - 1)
            counted_in_queue = False
            self.active += 1
            if waited and on_ready is not None:
                await on_ready((time.perf_counter() - t_wait) * 1000.0)
            yield
        finally:
            if acquired:
                self.active -= 1
                self._semaphore.release()
            elif counted_in_queue:
                self.queued = max(0, self.queued - 1)


def _select_auto_mode(prompt: str) -> VerificationMode:
    """Heuristically pick FAST for short simple queries and DEEP for coding/tricky queries."""
    lowered = prompt.lower()
    if len(prompt) > 120 or any(
        kw in lowered
        for kw in ("viết hàm", "write a", "def ", "class ", "implement", "bug", "error", "lỗi", "so sánh")
    ):
        return VerificationMode.DEEP
    return VerificationMode.FAST


def _build_consensus_agent(
    *,
    factory: ClientFactory,
    model: str,
    critic_model: str | None,
    ver_mode: VerificationMode,
    sandbox_timeout: float,
    calibrator: LearnedCalibrator | None = None,
) -> MultiAgentConsensus:
    gen_client = factory(model)
    critic_name = critic_model or model
    critic_client = gen_client if critic_name == model else factory(critic_name)
    return MultiAgentConsensus(
        gen_client,
        critic_client,
        mode=ver_mode,
        sandbox_timeout=sandbox_timeout,
        calibrator=calibrator,
    )


def _format_sse(event: str, data: str) -> str:
    """Format a single Server-Sent Events frame."""
    return f"event: {event}\ndata: {data}\n\n"


async def _run_ask(
    *,
    prompt: str,
    req: AskRequest,
    factory: ClientFactory,
    sandbox_timeout: float,
    calibrator: LearnedCalibrator | None,
    on_event: EventCallback | None = None,
) -> VerifiedResponse:
    if req.mode == "baseline":
        if on_event is not None:
            maybe = on_event(
                {
                    "node": "round1",
                    "label": "Baseline",
                    "status": "running",
                    "ms": None,
                    "detail": "Running single-agent baseline",
                }
            )
            if inspect.isawaitable(maybe):
                await maybe
        t0 = time.perf_counter()
        agent = SingleAgentBaseline(factory(req.model))
        result = await agent.run(prompt)
        if on_event is not None:
            maybe = on_event(
                {
                    "node": "round1",
                    "label": "Baseline",
                    "status": "done",
                    "ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "detail": f"{result.confidence.value} ({result.confidence_score:.2f})",
                }
            )
            if inspect.isawaitable(maybe):
                await maybe
        return result

    ver_mode = _select_auto_mode(prompt) if req.mode == "auto" else VerificationMode(req.mode)
    consensus = _build_consensus_agent(
        factory=factory,
        model=req.model,
        critic_model=req.critic_model,
        ver_mode=ver_mode,
        sandbox_timeout=sandbox_timeout,
        calibrator=calibrator,
    )
    return await consensus.run(prompt, on_event=on_event)


def create_app(
    *,
    client_factory: ClientFactory | None = None,
    feedback_path: Path | None = None,
    max_concurrent_requests: int | None = None,
    max_queued_requests: int | None = None,
) -> FastAPI:
    """Create and configure the Calibrated Consensus FastAPI app."""
    settings = load_settings()
    http_state: dict[str, httpx.AsyncClient | None] = {"client": None}

    def _get_http_client() -> httpx.AsyncClient | None:
        client = http_state["client"]
        if client is not None and not client.is_closed:
            return client
        return None

    factory = client_factory or _build_default_client_factory(
        settings.ollama_base_url, _get_http_client
    )
    resolved_feedback_path = feedback_path or _DEFAULT_FEEDBACK_PATH
    sandbox_timeout = float(settings.sandbox_timeout_seconds)
    limiter = _ConcurrencyLimiter(
        max_concurrent=(
            settings.max_concurrent_requests
            if max_concurrent_requests is None
            else max_concurrent_requests
        ),
        max_queued=(
            settings.max_queued_requests
            if max_queued_requests is None
            else max_queued_requests
        ),
    )
    calibrator: LearnedCalibrator | None = None
    if settings.calibrator_path:
        cal_file = Path(settings.calibrator_path)
        if cal_file.is_file():
            calibrator = LearnedCalibrator.load(cal_file)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        client = httpx.AsyncClient(
            base_url=settings.ollama_base_url.rstrip("/"),
            timeout=120.0,
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )
        http_state["client"] = client
        try:
            yield
        finally:
            http_state["client"] = None
            await client.aclose()

    web_app = FastAPI(
        title="Calibrated Consensus Web Studio",
        version="0.1.0",
        description="Interactive Multi-Agent Verification & Calibration Studio",
        lifespan=_lifespan,
    )

    @web_app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        del request
        return JSONResponse(
            status_code=500,
            content={"detail": f"Lỗi máy chủ nội bộ: {exc}"},
        )

    @web_app.get("/")
    async def index() -> FileResponse:
        return FileResponse(_STATIC_DIR / "index.html")

    @web_app.get("/api/health")
    async def health() -> dict[str, object]:
        base = settings.ollama_base_url.rstrip("/")
        models: list[str] = []
        status = "offline"
        shared_client = _get_http_client()
        try:
            if shared_client is not None:
                resp = await shared_client.get(f"{base}/api/tags", timeout=2.0)
            else:
                async with httpx.AsyncClient(base_url=base, timeout=2.0) as client:
                    resp = await client.get("/api/tags")
            resp.raise_for_status()
            payload = resp.json()
            models = [
                str(item["name"])
                for item in payload.get("models", [])
                if isinstance(item, dict) and item.get("name")
            ]
            status = "ok"
        except (httpx.HTTPError, OSError, ValueError):
            status = "offline"

        return {
            "status": status,
            "ollama_url": base,
            "models": models,
            "default_model": settings.local_model,
            "default_critic": "gemma3:4b" if "gemma3:4b" in models or not models else models[0],
            "calibrator_active": calibrator is not None,
            "max_concurrent_requests": limiter.max_concurrent,
            "max_queued_requests": limiter.max_queued,
            "active_requests": limiter.active,
            "queued_requests": limiter.queued,
        }

    def _overload_error() -> HTTPException:
        return HTTPException(
            status_code=429,
            detail=(
                f"Hệ thống đang quá tải ({limiter.active} đang xử lý, "
                f"{limiter.queued} đang chờ). Vui lòng thử lại sau."
            ),
        )

    @web_app.post("/api/ask", response_model=VerifiedResponse)
    async def ask(req: AskRequest) -> VerifiedResponse:
        prompt = req.prompt.strip()
        if not prompt:
            raise HTTPException(status_code=422, detail="Prompt must not be empty.")
        if not limiter.try_reserve():
            raise _overload_error()
        try:
            async with limiter.acquire_reserved():
                return await _run_ask(
                    prompt=prompt,
                    req=req,
                    factory=factory,
                    sandbox_timeout=sandbox_timeout,
                    calibrator=calibrator,
                )
        except (httpx.HTTPError, OSError) as exc:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Không kết nối được tới Ollama tại {settings.ollama_base_url}. "
                    f"Hãy chạy `ollama serve` trước. ({exc})"
                ),
            ) from exc

    @web_app.post("/api/ask/stream")
    async def ask_stream(req: AskRequest, request: Request) -> StreamingResponse:
        prompt = req.prompt.strip()
        if not prompt:
            raise HTTPException(status_code=422, detail="Prompt must not be empty.")
        if not limiter.try_reserve():
            raise _overload_error()

        queue: asyncio.Queue[str | None] = asyncio.Queue()
        reservation_claimed = False

        async def _emit_step(payload: dict[str, Any]) -> None:
            await queue.put(_format_sse("step", json.dumps(payload, ensure_ascii=False)))

        async def _worker() -> None:
            nonlocal reservation_claimed
            reservation_claimed = True
            try:
                async with limiter.acquire_reserved(
                    on_wait=lambda pos: _emit_step(
                        {
                            "node": "queue",
                            "label": "Hàng đợi",
                            "status": "running",
                            "ms": None,
                            "detail": f"Đang chờ slot xử lý (vị trí #{pos})...",
                        }
                    ),
                    on_ready=lambda wait_ms: _emit_step(
                        {
                            "node": "queue",
                            "label": "Hàng đợi",
                            "status": "done",
                            "ms": round(wait_ms, 1),
                            "detail": "Đã nhận slot xử lý",
                        }
                    ),
                ):
                    result = await _run_ask(
                        prompt=prompt,
                        req=req,
                        factory=factory,
                        sandbox_timeout=sandbox_timeout,
                        calibrator=calibrator,
                        on_event=_emit_step,
                    )
                await queue.put(_format_sse("result", result.model_dump_json()))
            except asyncio.CancelledError:
                raise
            except (httpx.HTTPError, OSError) as exc:
                err_payload = {
                    "detail": (
                        f"Không kết nối được tới Ollama tại {settings.ollama_base_url}. "
                        f"Hãy chạy `ollama serve` trước. ({exc})"
                    ),
                    "status_code": 503,
                }
                await queue.put(_format_sse("error", json.dumps(err_payload, ensure_ascii=False)))
            except Exception as exc:  # noqa: BLE001
                err_payload = {
                    "detail": f"Lỗi máy chủ nội bộ: {exc}",
                    "status_code": 500,
                }
                await queue.put(_format_sse("error", json.dumps(err_payload, ensure_ascii=False)))
            finally:
                queue.put_nowait(None)

        async def _event_stream() -> AsyncIterator[str]:
            task = asyncio.create_task(_worker())
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        chunk = await asyncio.wait_for(
                            queue.get(), timeout=_HEARTBEAT_INTERVAL_SECONDS
                        )
                    except TimeoutError:
                        if await request.is_disconnected():
                            break
                        yield ": keep-alive\n\n"
                        continue
                    if chunk is None:
                        break
                    yield chunk
            finally:
                if not task.done():
                    task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
                if not reservation_claimed:
                    limiter.cancel_reservation()

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={
                "Content-Type": "text/event-stream; charset=utf-8",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @web_app.post("/api/compare", response_model=CompareResponse)
    async def compare(req: CompareRequest) -> CompareResponse:
        prompt = req.prompt.strip()
        if not prompt:
            raise HTTPException(status_code=422, detail="Prompt must not be empty.")
        if not limiter.try_reserve():
            raise _overload_error()
        try:
            async with limiter.acquire_reserved():
                baseline_agent = SingleAgentBaseline(factory(req.model))
                consensus_agent = _build_consensus_agent(
                    factory=factory,
                    model=req.model,
                    critic_model=req.critic_model,
                    ver_mode=VerificationMode(req.verification_mode),
                    sandbox_timeout=sandbox_timeout,
                    calibrator=calibrator,
                )
                baseline_resp = await baseline_agent.run(prompt)
                verified_resp = await consensus_agent.run(prompt)
                return CompareResponse(baseline=baseline_resp, verified=verified_resp)
        except (httpx.HTTPError, OSError) as exc:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Không kết nối được tới Ollama tại {settings.ollama_base_url}. "
                    f"Hãy chạy `ollama serve` trước. ({exc})"
                ),
            ) from exc

    @web_app.post("/api/feedback")
    async def submit_feedback(req: FeedbackRequest) -> dict[str, object]:
        resolved_feedback_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": datetime.now(UTC).isoformat(),
            "prompt": req.prompt,
            "mode": req.mode,
            "model": req.model,
            "reason": req.reason.strip(),
            "answer_preview": req.answer_preview[:300],
        }
        with resolved_feedback_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return {"saved": True, "path": str(resolved_feedback_path)}

    return web_app


app = create_app()
