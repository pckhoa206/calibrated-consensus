"""Application configuration loaded from environment variables."""

import os

from dotenv import load_dotenv
from pydantic import BaseModel

_VALID_MODES = {"auto", "baseline", "fast", "standard", "deep"}


class Settings(BaseModel):
    """Runtime settings for local/cloud models and verification limits."""

    ollama_base_url: str = "http://127.0.0.1:11434"
    local_model: str = "qwen2.5:3b"
    critic_model: str = "gemma3:4b"
    remote_api_url: str = ""
    calibrator_path: str = ""
    cloud_provider: str = "gemini"
    cloud_model: str = "gemini-2.5-flash"
    gemini_api_key: str = ""
    max_verification_cost_multiplier: float = 3.0
    sandbox_timeout_seconds: int = 10
    max_concurrent_requests: int = 4
    max_queued_requests: int = 16
    rate_limit_per_minute: int = 20
    default_mode: str = "deep"
    ollama_warmup_models: str = ""
    enable_api_docs: bool = True


def load_settings() -> Settings:
    """Load environment variables from .env (if present) and return Settings."""
    load_dotenv()
    raw_mode = os.getenv("DEFAULT_VERIFICATION_MODE", "deep").strip().lower()
    default_mode = raw_mode if raw_mode in _VALID_MODES else "deep"
    enable_api_docs = os.getenv("ENABLE_API_DOCS", "true").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    return Settings(
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        local_model=os.getenv("LOCAL_MODEL", "qwen2.5:3b"),
        critic_model=os.getenv("CRITIC_MODEL", "gemma3:4b"),
        remote_api_url=os.getenv("CALIBRATED_REMOTE_URL", ""),
        calibrator_path=os.getenv("CALIBRATOR_PATH", ""),
        cloud_provider=os.getenv("CLOUD_PROVIDER", "gemini"),
        cloud_model=os.getenv("CLOUD_MODEL", "gemini-2.5-flash"),
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        max_verification_cost_multiplier=float(
            os.getenv("MAX_VERIFICATION_COST_MULTIPLIER", "3.0")
        ),
        sandbox_timeout_seconds=int(os.getenv("SANDBOX_TIMEOUT_SECONDS", "10")),
        max_concurrent_requests=max(1, int(os.getenv("MAX_CONCURRENT_REQUESTS", "4"))),
        max_queued_requests=max(0, int(os.getenv("MAX_QUEUED_REQUESTS", "16"))),
        rate_limit_per_minute=max(0, int(os.getenv("RATE_LIMIT_PER_MINUTE", "20"))),
        default_mode=default_mode,
        ollama_warmup_models=os.getenv("OLLAMA_WARMUP_MODELS", "").strip(),
        enable_api_docs=enable_api_docs,
    )
