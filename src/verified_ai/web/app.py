"""FastAPI application exposing verification, comparison, health, and feedback endpoints."""

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from verified_ai.agents import MultiAgentConsensus, SingleAgentBaseline
from verified_ai.config import load_settings
from verified_ai.eval.calibrator import LearnedCalibrator
from verified_ai.llm import LLMClient, OllamaClient
from verified_ai.schemas import VerificationMode, VerifiedResponse

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_DEFAULT_FEEDBACK_PATH = Path("data/results/feedback.jsonl")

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


def _build_default_client_factory(base_url: str) -> ClientFactory:
    def _factory(model_name: str) -> LLMClient:
        return OllamaClient(model=model_name, base_url=base_url)

    return _factory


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


def create_app(
    *,
    client_factory: ClientFactory | None = None,
    feedback_path: Path | None = None,
) -> FastAPI:
    """Create and configure the Calibrated Consensus FastAPI app."""
    settings = load_settings()
    factory = client_factory or _build_default_client_factory(settings.ollama_base_url)
    resolved_feedback_path = feedback_path or _DEFAULT_FEEDBACK_PATH
    sandbox_timeout = float(settings.sandbox_timeout_seconds)
    calibrator: LearnedCalibrator | None = None
    if settings.calibrator_path:
        cal_file = Path(settings.calibrator_path)
        if cal_file.is_file():
            calibrator = LearnedCalibrator.load(cal_file)

    web_app = FastAPI(
        title="Calibrated Consensus Web Studio",
        version="0.1.0",
        description="Interactive Multi-Agent Verification & Calibration Studio",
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
        try:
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
        }

    @web_app.post("/api/ask", response_model=VerifiedResponse)
    async def ask(req: AskRequest) -> VerifiedResponse:
        prompt = req.prompt.strip()
        if not prompt:
            raise HTTPException(status_code=422, detail="Prompt must not be empty.")
        try:
            if req.mode == "baseline":
                agent = SingleAgentBaseline(factory(req.model))
                return await agent.run(prompt)

            ver_mode = (
                _select_auto_mode(prompt)
                if req.mode == "auto"
                else VerificationMode(req.mode)
            )
            consensus = _build_consensus_agent(
                factory=factory,
                model=req.model,
                critic_model=req.critic_model,
                ver_mode=ver_mode,
                sandbox_timeout=sandbox_timeout,
                calibrator=calibrator,
            )
            return await consensus.run(prompt)
        except (httpx.HTTPError, OSError) as exc:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Không kết nối được tới Ollama tại {settings.ollama_base_url}. "
                    f"Hãy chạy `ollama serve` trước. ({exc})"
                ),
            ) from exc

    @web_app.post("/api/compare", response_model=CompareResponse)
    async def compare(req: CompareRequest) -> CompareResponse:
        prompt = req.prompt.strip()
        if not prompt:
            raise HTTPException(status_code=422, detail="Prompt must not be empty.")
        try:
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
