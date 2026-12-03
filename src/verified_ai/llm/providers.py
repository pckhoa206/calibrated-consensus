"""Shared cloud provider presets, URL validation, and secret-scrubbing utilities."""

import ipaddress
from typing import Any
from urllib.parse import urlparse

CLOUD_PROVIDER_BASE_URLS: dict[str, str] = {
    "openrouter": "https://openrouter.ai/api/v1",
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
}

BLOCKED_METADATA_HOSTS: frozenset[str] = frozenset(
    {
        "169.254.169.254",
        "metadata.google.internal",
        "metadata.goog",
        "100.100.100.200",
    }
)

GRADIO_PROVIDER_PRESETS: dict[str, dict[str, Any]] = {
    "hf_local": {
        "label": "Built-in ZeroGPU (Qwen2.5-Coder-1.5B — Miễn phí, không cần Key)",
        "requires_api_key": False,
        "base_url": None,
        "default_model": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "default_critic": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "default_mode": "standard",
    },
    "openrouter": {
        "label": "OpenRouter (BYOK — nhiều model miễn phí)",
        "requires_api_key": True,
        "base_url": CLOUD_PROVIDER_BASE_URLS["openrouter"],
        "default_model": "qwen/qwen-2.5-7b-instruct:free",
        "default_critic": "google/gemma-3-4b-it:free",
        "default_mode": "deep",
    },
    "groq": {
        "label": "Groq (BYOK — tốc độ cao)",
        "requires_api_key": True,
        "base_url": CLOUD_PROVIDER_BASE_URLS["groq"],
        "default_model": "llama-3.1-8b-instant",
        "default_critic": "qwen/qwen3-32b",
        "default_mode": "deep",
    },
    "gemini": {
        "label": "Google Gemini (BYOK)",
        "requires_api_key": True,
        "base_url": CLOUD_PROVIDER_BASE_URLS["gemini"],
        "default_model": "gemini-2.5-flash-lite",
        "default_critic": "gemini-2.5-flash",
        "default_mode": "deep",
    },
    "openai_compatible": {
        "label": "Custom OpenAI-Compatible (BYOK)",
        "requires_api_key": True,
        "base_url": "",
        "default_model": "gpt-4o-mini",
        "default_critic": "gpt-4o-mini",
        "default_mode": "deep",
    },
}


def validate_and_resolve_cloud_base_url(provider: str, api_base_url: str | None) -> str:
    """Validate and resolve the target OpenAI-compatible base URL.

    Raises `ValueError` with a user-facing Vietnamese message if the custom URL
    uses an invalid scheme or targets cloud metadata / link-local addresses.
    """
    if provider in CLOUD_PROVIDER_BASE_URLS:
        return CLOUD_PROVIDER_BASE_URLS[provider]

    raw = (api_base_url or "").strip()
    parsed = urlparse(raw)
    hostname = (parsed.hostname or "").lower().rstrip(".")
    if parsed.scheme not in {"http", "https"} or not hostname:
        raise ValueError(
            "Vui lòng nhập api_base_url hợp lệ (bắt đầu bằng http:// hoặc https://)."
        )

    if hostname in BLOCKED_METADATA_HOSTS:
        raise ValueError("api_base_url không được phép trỏ tới địa chỉ metadata nội bộ.")

    try:
        ip_obj = ipaddress.ip_address(hostname)
    except ValueError:
        ip_obj = None
    if ip_obj is not None and ip_obj.is_link_local:
        raise ValueError("api_base_url không được phép trỏ tới địa chỉ link-local/metadata.")

    return raw.rstrip("/")


def scrub_secret(text: str, secret: str) -> str:
    """Redact any accidental occurrence of an API key from error text."""
    if not secret:
        return text
    return text.replace(secret, "[REDACTED]")
