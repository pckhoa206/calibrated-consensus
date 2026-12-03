"""FastAPI application exposing verification, comparison, health, and feedback endpoints."""

import asyncio
import inspect
import ipaddress
import json
import logging
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from verified_ai.agents import MultiAgentConsensus, SingleAgentBaseline
from verified_ai.agents.consensus import EventCallback
from verified_ai.config import Settings, load_settings
from verified_ai.eval.calibrator import LearnedCalibrator
from verified_ai.llm import LLMClient, OllamaClient, OpenAICompatibleClient
from verified_ai.schemas import VerificationMode, VerifiedResponse

logger = logging.getLogger(__name__)

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_DEFAULT_FEEDBACK_PATH = Path("data/results/feedback.jsonl")
_HEARTBEAT_INTERVAL_SECONDS = 10.0
_SECURITY_HEADERS: dict[str, str] = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "SAMEORIGIN",
}

ProviderName = Literal["ollama", "openrouter", "groq", "gemini", "openai_compatible"]
ClientFactory = Callable[[str], LLMClient]
CloudClientFactory = Callable[[ProviderName, str, str, str], LLMClient]

_CLOUD_PROVIDER_BASE_URLS: dict[str, str] = {
    "openrouter": "https://openrouter.ai/api/v1",
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
}

_BLOCKED_METADATA_HOSTS: frozenset[str] = frozenset(
    {
        "169.254.169.254",
        "metadata.google.internal",
        "metadata.goog",
        "100.100.100.200",
    }
)


class AskRequest(BaseModel):
    """Payload for a single verification run."""

    prompt: str = Field(min_length=1, max_length=12_000)
    mode: Literal["auto", "baseline", "fast", "standard", "deep"] = "deep"
    model: str = "qwen2.5:3b"
    critic_model: str | None = None
    provider: ProviderName = "ollama"
    api_base_url: str | None = None


class CompareRequest(BaseModel):
    """Payload for side-by-side Baseline vs. Multi-Agent Consensus comparison (FR-15)."""

    prompt: str = Field(min_length=1, max_length=12_000)
    model: str = "qwen2.5:3b"
    critic_model: str | None = None
    verification_mode: Literal["fast", "standard", "deep"] = "deep"
    provider: ProviderName = "ollama"
    api_base_url: str | None = None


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


def _build_provider_presets(settings: Settings) -> list[dict[str, object]]:
    """Return UI-facing preset metadata for built-in Ollama and BYOK cloud providers."""
    return [
        {
            "id": "ollama",
            "label": "Built-in / Local Ollama",
            "requires_api_key": False,
            "base_url": None,
            "default_model": settings.local_model,
            "default_critic": settings.critic_model,
        },
        {
            "id": "openrouter",
            "label": "OpenRouter (BYOK)",
            "requires_api_key": True,
            "base_url": _CLOUD_PROVIDER_BASE_URLS["openrouter"],
            "default_model": "qwen/qwen-2.5-7b-instruct:free",
            "default_critic": "google/gemma-3-4b-it:free",
        },
        {
            "id": "groq",
            "label": "Groq (BYOK)",
            "requires_api_key": True,
            "base_url": _CLOUD_PROVIDER_BASE_URLS["groq"],
            "default_model": "llama-3.1-8b-instant",
            "default_critic": "qwen/qwen3-32b",
        },
        {
            "id": "gemini",
            "label": "Google Gemini (BYOK)",
            "requires_api_key": True,
            "base_url": _CLOUD_PROVIDER_BASE_URLS["gemini"],
            "default_model": "gemini-2.5-flash-lite",
            "default_critic": "gemini-2.5-flash",
        },
        {
            "id": "openai_compatible",
            "label": "Custom OpenAI-Compatible (BYOK)",
            "requires_api_key": True,
            "base_url": "",
            "default_model": "gpt-4o-mini",
            "default_critic": "gpt-4o-mini",
        },
    ]


def _validate_and_resolve_base_url(
    provider: ProviderName, api_base_url: str | None
) -> str:
    """Validate and return the target OpenAI-compatible base URL for cloud providers."""
    if provider in _CLOUD_PROVIDER_BASE_URLS:
        return _CLOUD_PROVIDER_BASE_URLS[provider]

    raw = (api_base_url or "").strip()
    parsed = urlparse(raw)
    hostname = (parsed.hostname or "").lower().rstrip(".")
    if parsed.scheme not in {"http", "https"} or not hostname:
        raise HTTPException(
            status_code=400,
            detail="Vui lòng nhập api_base_url hợp lệ (bắt đầu bằng http:// hoặc https://).",
        )

    if hostname in _BLOCKED_METADATA_HOSTS:
        raise HTTPException(
            status_code=400,
            detail="api_base_url không được phép trỏ tới địa chỉ metadata nội bộ.",
        )

    try:
        ip_obj = ipaddress.ip_address(hostname)
    except ValueError:
        ip_obj = None
    if ip_obj is not None and ip_obj.is_link_local:
        raise HTTPException(
            status_code=400,
            detail="api_base_url không được phép trỏ tới địa chỉ link-local/metadata.",
        )

    return raw.rstrip("/")


def _scrub_secret(text: str, secret: str) -> str:
    """Redact any accidental occurrence of an API key from error details."""
    if not secret:
        return text
    return text.replace(secret, "[REDACTED]")


def _map_llm_error(
    exc: Exception,
    *,
    provider: ProviderName,
    ollama_base_url: str,
    api_key: str = "",
) -> tuple[int, str]:
    """Map upstream HTTP/network exceptions to clean status codes without leaking internals."""
    scrubbed = _scrub_secret(str(exc), api_key)
    if provider == "ollama":
        logger.warning(
            "Upstream Ollama error (base_url=%s, type=%s): %s",
            ollama_base_url,
            type(exc).__name__,
            scrubbed,
        )
        return (
            503,
            (
                "Không kết nối được tới dịch vụ Ollama nội bộ. "
                "Hãy kiểm tra dịch vụ Ollama hoặc chuyển sang chế độ BYOK Cloud API."
            ),
        )

    logger.warning(
        "Upstream LLM error (provider=%s, type=%s): %s",
        provider,
        type(exc).__name__,
        scrubbed,
    )
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        if code in {401, 403}:
            return 401, "API Key không hợp lệ hoặc bị từ chối bởi nhà cung cấp."
        if code == 429:
            return 429, "Nhà cung cấp đang giới hạn tần suất (429). Vui lòng thử lại sau."
    return (
        503,
        "Không kết nối được tới nhà cung cấp LLM. Vui lòng kiểm tra cấu hình hoặc thử lại sau.",
    )


def _model_is_installed(expected: str, installed_models: list[str]) -> bool:
    """Check if an expected Ollama model tag is present in `/api/tags` output."""
    return expected in installed_models or (
        ":" not in expected and f"{expected}:latest" in installed_models
    )


def _build_default_client_factory(
    base_url: str,
    get_http_client: Callable[[], httpx.AsyncClient | None] | None = None,
) -> ClientFactory:
    def _factory(model_name: str) -> LLMClient:
        shared = get_http_client() if get_http_client is not None else None
        return OllamaClient(model=model_name, base_url=base_url, http_client=shared)

    return _factory


class _PerIPRateLimiter:
    """Sliding 60-second per-IP request rate limiter (`0` disables limiting)."""

    def __init__(self, max_requests_per_minute: int) -> None:
        self.max_requests_per_minute = max(0, max_requests_per_minute)
        self._hits: dict[str, deque[float]] = {}

    def allow(self, client_ip: str, *, now: float | None = None) -> bool:
        if self.max_requests_per_minute <= 0:
            return True
        ts = time.monotonic() if now is None else now
        cutoff = ts - 60.0
        bucket = self._hits.get(client_ip)
        if bucket is None:
            bucket = deque()
            self._hits[client_ip] = bucket
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_requests_per_minute:
            return False
        bucket.append(ts)
        if len(self._hits) > 2048:
            stale = [ip for ip, b in self._hits.items() if not b or b[-1] <= cutoff]
            for ip in stale:
                del self._hits[ip]
        return True


def _extract_client_ip(request: Request) -> str:
    """Resolve client IP from X-Forwarded-For (first hop) or direct peer address."""
    forwarded = request.headers.get("x-forwarded-for", "").strip()
    if forwarded:
        first = forwarded.split(",", 1)[0].strip()
        if first:
            return first
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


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
        for kw in (
            "viết hàm",
            "write a",
            "def ",
            "class ",
            "implement",
            "bug",
            "error",
            "lỗi",
            "so sánh",
        )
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
    if ver_mode == VerificationMode.FAST:
        critic_client = gen_client
    else:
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
    cloud_client_factory: CloudClientFactory | None = None,
    feedback_path: Path | None = None,
    max_concurrent_requests: int | None = None,
    max_queued_requests: int | None = None,
    rate_limit_per_minute: int | None = None,
    enable_api_docs: bool | None = None,
) -> FastAPI:
    """Create and configure the Calibrated Consensus FastAPI app."""
    settings = load_settings()
    http_state: dict[str, httpx.AsyncClient | None] = {
        "ollama": None,
        "cloud": None,
    }

    def _get_ollama_http_client() -> httpx.AsyncClient | None:
        client = http_state["ollama"]
        if client is not None and not client.is_closed:
            return client
        return None

    def _get_cloud_http_client() -> httpx.AsyncClient | None:
        client = http_state["cloud"]
        if client is not None and not client.is_closed:
            return client
        return None

    factory = client_factory or _build_default_client_factory(
        settings.ollama_base_url, _get_ollama_http_client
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
    rate_limiter = _PerIPRateLimiter(
        settings.rate_limit_per_minute
        if rate_limit_per_minute is None
        else max(0, rate_limit_per_minute)
    )
    expected_models = [
        item.strip()
        for item in settings.ollama_warmup_models.split(",")
        if item.strip()
    ]
    provider_presets = _build_provider_presets(settings)

    calibrator: LearnedCalibrator | None = None
    if settings.calibrator_path:
        cal_file = Path(settings.calibrator_path)
        if cal_file.is_file():
            calibrator = LearnedCalibrator.load(cal_file)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        ollama_client = httpx.AsyncClient(
            base_url=settings.ollama_base_url.rstrip("/"),
            timeout=120.0,
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )
        cloud_client = httpx.AsyncClient(
            timeout=120.0,
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )
        http_state["ollama"] = ollama_client
        http_state["cloud"] = cloud_client
        try:
            yield
        finally:
            http_state["ollama"] = None
            http_state["cloud"] = None
            await ollama_client.aclose()
            await cloud_client.aclose()

    docs_enabled = settings.enable_api_docs if enable_api_docs is None else enable_api_docs

    web_app = FastAPI(
        title="Calibrated Consensus Web Studio",
        version="0.1.0",
        description="Interactive Multi-Agent Verification & Calibration Studio",
        lifespan=_lifespan,
        docs_url="/docs" if docs_enabled else None,
        redoc_url="/redoc" if docs_enabled else None,
        openapi_url="/openapi.json" if docs_enabled else None,
    )

    @web_app.middleware("http")
    async def add_security_headers(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        response = await call_next(request)
        for header_name, header_value in _SECURITY_HEADERS.items():
            response.headers.setdefault(header_name, header_value)
        return response

    @web_app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        secret = request.headers.get("x-llm-api-key", "").strip()
        error_id = uuid.uuid4().hex[:8]
        logger.exception("Unhandled error [%s]: %s", error_id, _scrub_secret(str(exc), secret))
        return JSONResponse(
            status_code=500,
            content={
                "detail": (
                    f"Lỗi máy chủ nội bộ (mã tham chiếu: {error_id}). Vui lòng thử lại sau."
                ),
                "error_id": error_id,
            },
            headers=_SECURITY_HEADERS,
        )

    def _enforce_rate_limit(request: Request) -> None:
        client_ip = _extract_client_ip(request)
        if not rate_limiter.allow(client_ip):
            raise HTTPException(
                status_code=429,
                detail=(
                    f"Quá nhiều yêu cầu từ IP này "
                    f"(tối đa {rate_limiter.max_requests_per_minute} yêu cầu/phút). "
                    "Vui lòng thử lại sau."
                ),
            )

    def _resolve_request_factory(
        provider: ProviderName,
        api_base_url: str | None,
        request: Request,
    ) -> tuple[ClientFactory, str]:
        if provider == "ollama":
            return factory, ""

        api_key = request.headers.get("x-llm-api-key", "").strip()
        if not api_key:
            raise HTTPException(
                status_code=400,
                detail="Vui lòng nhập API Key (header X-LLM-API-Key) cho nhà cung cấp cloud.",
            )
        base_url = _validate_and_resolve_base_url(provider, api_base_url)

        if cloud_client_factory is not None:
            def _injected_cloud_factory(model_name: str) -> LLMClient:
                return cloud_client_factory(provider, model_name, api_key, base_url)

            return _injected_cloud_factory, api_key

        extra_headers = (
            {"X-Title": "Calibrated Consensus"} if provider == "openrouter" else None
        )

        def _default_cloud_factory(model_name: str) -> LLMClient:
            return OpenAICompatibleClient(
                model=model_name,
                api_key=api_key,
                base_url=base_url,
                http_client=_get_cloud_http_client(),
                extra_headers=extra_headers,
            )

        return _default_cloud_factory, api_key

    @web_app.get("/")
    async def index() -> FileResponse:
        return FileResponse(_STATIC_DIR / "index.html")

    @web_app.get("/api/health")
    async def health() -> dict[str, object]:
        base = settings.ollama_base_url.rstrip("/")
        models: list[str] = []
        status = "offline"
        shared_client = _get_ollama_http_client()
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

        ollama_warming_up = bool(expected_models) and not all(
            _model_is_installed(m, models) for m in expected_models
        )
        default_critic = (
            settings.critic_model
            if settings.critic_model in models or not models
            else models[0]
        )

        return {
            "status": status,
            "models": models,
            "default_model": settings.local_model,
            "default_critic": default_critic,
            "default_mode": settings.default_mode,
            "expected_models": expected_models,
            "ollama_warming_up": ollama_warming_up,
            "providers": provider_presets,
            "calibrator_active": calibrator is not None,
            "max_concurrent_requests": limiter.max_concurrent,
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
    async def ask(req: AskRequest, request: Request) -> VerifiedResponse:
        prompt = req.prompt.strip()
        if not prompt:
            raise HTTPException(status_code=422, detail="Prompt must not be empty.")
        _enforce_rate_limit(request)
        req_factory, api_key = _resolve_request_factory(
            req.provider, req.api_base_url, request
        )
        if not limiter.try_reserve():
            raise _overload_error()
        try:
            async with limiter.acquire_reserved():
                return await _run_ask(
                    prompt=prompt,
                    req=req,
                    factory=req_factory,
                    sandbox_timeout=sandbox_timeout,
                    calibrator=calibrator,
                )
        except (httpx.HTTPError, OSError) as exc:
            status_code, detail = _map_llm_error(
                exc,
                provider=req.provider,
                ollama_base_url=settings.ollama_base_url,
                api_key=api_key,
            )
            raise HTTPException(status_code=status_code, detail=detail) from exc

    @web_app.post("/api/ask/stream")
    async def ask_stream(req: AskRequest, request: Request) -> StreamingResponse:
        prompt = req.prompt.strip()
        if not prompt:
            raise HTTPException(status_code=422, detail="Prompt must not be empty.")
        _enforce_rate_limit(request)
        req_factory, api_key = _resolve_request_factory(
            req.provider, req.api_base_url, request
        )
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
                        factory=req_factory,
                        sandbox_timeout=sandbox_timeout,
                        calibrator=calibrator,
                        on_event=_emit_step,
                    )
                await queue.put(_format_sse("result", result.model_dump_json()))
            except asyncio.CancelledError:
                raise
            except (httpx.HTTPError, OSError) as exc:
                status_code, detail = _map_llm_error(
                    exc,
                    provider=req.provider,
                    ollama_base_url=settings.ollama_base_url,
                    api_key=api_key,
                )
                err_payload = {"detail": detail, "status_code": status_code}
                await queue.put(_format_sse("error", json.dumps(err_payload, ensure_ascii=False)))
            except Exception as exc:
                error_id = uuid.uuid4().hex[:8]
                scrubbed = _scrub_secret(str(exc), api_key)
                logger.exception("Unhandled error [%s]: %s", error_id, scrubbed)
                err_payload = {
                    "detail": (
                        f"Lỗi máy chủ nội bộ (mã tham chiếu: {error_id}). Vui lòng thử lại sau."
                    ),
                    "error_id": error_id,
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
    async def compare(req: CompareRequest, request: Request) -> CompareResponse:
        prompt = req.prompt.strip()
        if not prompt:
            raise HTTPException(status_code=422, detail="Prompt must not be empty.")
        _enforce_rate_limit(request)
        req_factory, api_key = _resolve_request_factory(
            req.provider, req.api_base_url, request
        )
        if not limiter.try_reserve():
            raise _overload_error()
        try:
            async with limiter.acquire_reserved():
                baseline_agent = SingleAgentBaseline(req_factory(req.model))
                consensus_agent = _build_consensus_agent(
                    factory=req_factory,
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
            status_code, detail = _map_llm_error(
                exc,
                provider=req.provider,
                ollama_base_url=settings.ollama_base_url,
                api_key=api_key,
            )
            raise HTTPException(status_code=status_code, detail=detail) from exc

    @web_app.post("/api/feedback")
    async def submit_feedback(req: FeedbackRequest, request: Request) -> dict[str, object]:
        _enforce_rate_limit(request)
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
        return {"saved": True}

    return web_app


app = create_app()
