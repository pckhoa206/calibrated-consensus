"""Minimalist Studio UI entrypoint for Hugging Face Spaces (ZeroGPU + BYOK Cloud)."""

from __future__ import annotations

import os
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Literal

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

if os.getenv("SPACE_ID") and not os.getenv("HF_HOME"):
    os.environ["HF_HOME"] = "/tmp/hf_cache"

import gradio as gr

from verified_ai.gradio_service import (
    GradioProviderName,
    load_default_calibrator,
    run_compare_pair,
    stream_verified_studio,
)
from verified_ai.llm.providers import GRADIO_PROVIDER_PRESETS

_CALIBRATOR = load_default_calibrator()
_SANDBOX_TIMEOUT = float(os.getenv("SANDBOX_TIMEOUT_SECONDS", "8"))

_PROVIDER_CHOICES: list[tuple[str, str]] = [
    (str(meta["label"]), key) for key, meta in GRADIO_PROVIDER_PRESETS.items()
]

_PROVIDER_SHORT_LABELS: dict[str, str] = {
    "hf_local": "Built-in ZeroGPU (Qwen 1.5B · Miễn phí)",
    "openrouter": "OpenRouter (BYOK)",
    "groq": "Groq (BYOK)",
    "gemini": "Google Gemini (BYOK)",
    "openai_compatible": "Custom OpenAI-Compatible (BYOK)",
}

_MODE_CHOICES: list[tuple[str, str]] = [
    ("Tiêu chuẩn (Khuyên dùng)", "standard"),
    ("Nhanh · 1 AI", "fast"),
    ("Tranh luận 2 AI", "deep"),
    ("Tự động", "auto"),
    ("Baseline", "baseline"),
]

_CUSTOM_CSS = """
:root {
  color-scheme: light dark;
  --cc-bg-page: #f8fafc;
  --cc-surface: rgba(255, 255, 255, 0.92);
  --cc-surface-subtle: #f1f5f9;
  --cc-text: #0f172a;
  --cc-text-muted: #475569;
  --cc-border: rgba(100, 116, 139, 0.24);
  --cc-border-strong: rgba(71, 85, 105, 0.4);
  --cc-accent: #059669;
  --cc-accent-hover: #047857;
  --cc-accent-soft: rgba(5, 150, 105, 0.11);
  --cc-on-accent: #ffffff;
  --cc-danger: #dc2626;
  --cc-danger-soft: rgba(220, 38, 38, 0.1);
  --cc-warn: #b45309;
  --cc-warn-soft: rgba(217, 119, 6, 0.11);
  --cc-shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.04), 0 6px 18px -6px rgba(15, 23, 42, 0.07);
  --cc-shadow-focus: 0 0 0 3px rgba(5, 150, 105, 0.18), 0 10px 26px -10px rgba(15, 23, 42, 0.12);
  --cc-ease: cubic-bezier(0.22, 1, 0.36, 1);
}

.dark {
  --cc-bg-page: #0f172a;
  --cc-surface: rgba(27, 35, 54, 0.9);
  --cc-surface-subtle: rgba(39, 47, 66, 0.85);
  --cc-text: #f8fafc;
  --cc-text-muted: #94a3b8;
  --cc-border: rgba(148, 163, 184, 0.22);
  --cc-border-strong: rgba(148, 163, 184, 0.42);
  --cc-accent: #22c55e;
  --cc-accent-hover: #16a34a;
  --cc-accent-soft: rgba(34, 197, 94, 0.14);
  --cc-on-accent: #052e16;
  --cc-danger: #f87171;
  --cc-danger-soft: rgba(248, 113, 113, 0.14);
  --cc-warn: #fbbf24;
  --cc-warn-soft: rgba(251, 191, 36, 0.14);
  --cc-shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.25), 0 8px 24px -8px rgba(0, 0, 0, 0.45);
  --cc-shadow-focus: 0 0 0 3px rgba(34, 197, 94, 0.22), 0 12px 28px -10px rgba(0, 0, 0, 0.55);
}

@media (prefers-color-scheme: dark) {
  :root {
    --cc-bg-page: #0f172a;
    --cc-surface: rgba(27, 35, 54, 0.9);
    --cc-surface-subtle: rgba(39, 47, 66, 0.85);
    --cc-text: #f8fafc;
    --cc-text-muted: #94a3b8;
    --cc-border: rgba(148, 163, 184, 0.22);
    --cc-border-strong: rgba(148, 163, 184, 0.42);
    --cc-accent: #22c55e;
    --cc-accent-hover: #16a34a;
    --cc-accent-soft: rgba(34, 197, 94, 0.14);
    --cc-on-accent: #052e16;
    --cc-danger: #f87171;
    --cc-danger-soft: rgba(248, 113, 113, 0.14);
    --cc-warn: #fbbf24;
    --cc-warn-soft: rgba(251, 191, 36, 0.14);
    --cc-shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.25), 0 8px 24px -8px rgba(0, 0, 0, 0.45);
    --cc-shadow-focus: 0 0 0 3px rgba(34, 197, 94, 0.22), 0 12px 28px -10px rgba(0, 0, 0, 0.55);
  }
}

.gradio-container {
  max-width: 900px !important;
  margin: 0 auto !important;
  padding: 20px 18px 52px !important;
}

footer {
  display: none !important;
}

button,
[role="tab"],
.cc-settings-acc summary,
.cc-evidence-acc summary {
  cursor: pointer !important;
}

button:focus-visible,
textarea:focus-visible,
select:focus-visible,
input:focus-visible,
[role="tab"]:focus-visible,
summary:focus-visible {
  outline: 2px solid var(--cc-accent) !important;
  outline-offset: 2px !important;
}

.cc-header {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 4px 2px 16px;
  margin-bottom: 14px;
  border-bottom: 1px solid var(--cc-border);
  animation: cc-fade-up 340ms var(--cc-ease) backwards;
}

.cc-brand-left {
  display: flex;
  align-items: center;
  gap: 12px;
}

.cc-logo-mark {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 38px;
  height: 38px;
  flex-shrink: 0;
  border-radius: 10px;
  border: 1px solid rgba(34, 197, 94, 0.32);
  background: var(--cc-accent-soft);
  color: var(--cc-accent);
}

.cc-brand-title {
  margin: 0;
  font-size: 1.28rem;
  font-weight: 650;
  letter-spacing: -0.02em;
  line-height: 1.2;
}

.cc-brand-sub {
  margin: 3px 0 0;
  font-size: 0.86rem;
  color: var(--cc-text-muted);
}

.cc-badges {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.cc-badge {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 5px 11px;
  border-radius: 999px;
  font-size: 0.75rem;
  font-weight: 500;
  border: 1px solid var(--cc-border);
  background: var(--cc-surface-subtle);
  color: var(--cc-text-muted);
}

.cc-badge-accent {
  border-color: rgba(34, 197, 94, 0.34);
  background: var(--cc-accent-soft);
  color: var(--cc-accent);
}

.cc-live-dot {
  position: relative;
  width: 7px;
  height: 7px;
  border-radius: 999px;
  background: var(--cc-accent);
}

.cc-live-dot::after {
  content: "";
  position: absolute;
  inset: -3px;
  border-radius: 999px;
  border: 1.5px solid var(--cc-accent);
  animation: cc-live-pulse 2s var(--cc-ease) infinite;
}

.cc-composer {
  position: relative;
  z-index: 30;
  overflow: visible !important;
  border: 1px solid var(--cc-border) !important;
  border-radius: 14px !important;
  padding: 12px 14px !important;
  background: var(--cc-surface) !important;
  box-shadow: var(--cc-shadow-sm) !important;
  gap: 10px !important;
  transition: border-color 180ms var(--cc-ease), box-shadow 220ms var(--cc-ease) !important;
  animation: cc-fade-up 380ms var(--cc-ease) 40ms backwards;
}

.cc-composer:focus-within {
  border-color: var(--cc-accent) !important;
  box-shadow: var(--cc-shadow-focus) !important;
}

.cc-composer textarea {
  resize: vertical !important;
  border: none !important;
  box-shadow: none !important;
  background: transparent !important;
  font-size: 0.96rem !important;
  line-height: 1.58 !important;
  padding: 4px 2px !important;
}

.cc-composer textarea:focus {
  outline: none !important;
}

.cc-composer-bar {
  align-items: center !important;
  justify-content: space-between !important;
  flex-wrap: wrap !important;
  gap: 10px !important;
  padding-top: 10px;
  border-top: 1px solid var(--cc-border);
}

.cc-mode-radio {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
}

.cc-mode-radio .wrap {
  display: flex !important;
  flex-wrap: wrap !important;
  gap: 6px !important;
}

.cc-mode-radio label {
  display: inline-flex !important;
  align-items: center !important;
  gap: 6px !important;
  padding: 6px 11px !important;
  border-radius: 999px !important;
  border: 1px solid var(--cc-border) !important;
  background: var(--cc-surface-subtle) !important;
  font-size: 0.79rem !important;
  font-weight: 500 !important;
  cursor: pointer !important;
  transition: border-color 160ms var(--cc-ease), background-color 160ms var(--cc-ease), color 160ms var(--cc-ease) !important;
}

.cc-mode-radio label:hover {
  border-color: var(--cc-accent) !important;
}

.cc-mode-radio label.selected,
.cc-mode-radio label:has(input:checked) {
  border-color: var(--cc-accent) !important;
  background: var(--cc-accent-soft) !important;
  color: var(--cc-accent) !important;
}

.cc-primary-btn button {
  font-weight: 600 !important;
  border-radius: 10px !important;
  transition: background-color 160ms var(--cc-ease), transform 160ms var(--cc-ease), box-shadow 180ms var(--cc-ease) !important;
}

.cc-primary-btn button:hover:not(:disabled) {
  transform: translateY(-1px);
}

.cc-primary-btn button:active:not(:disabled) {
  transform: translateY(0);
}

.cc-chips {
  gap: 8px !important;
  margin: 10px 0 12px !important;
  flex-wrap: wrap !important;
  animation: cc-fade-up 400ms var(--cc-ease) 80ms backwards;
}

.cc-chip-btn {
  border-radius: 999px !important;
  font-size: 0.8rem !important;
  font-weight: 500 !important;
  border: 1px solid var(--cc-border) !important;
  background: var(--cc-surface-subtle) !important;
  transition: border-color 160ms var(--cc-ease), background-color 160ms var(--cc-ease), transform 160ms var(--cc-ease) !important;
}

.cc-chip-btn:hover {
  border-color: var(--cc-accent) !important;
  background: var(--cc-accent-soft) !important;
  transform: translateY(-1px);
}

.cc-settings-acc,
.cc-evidence-acc {
  overflow: visible !important;
  border: 1px solid var(--cc-border) !important;
  border-radius: 12px !important;
  background: var(--cc-surface) !important;
  margin-bottom: 12px !important;
  transition: border-color 180ms var(--cc-ease) !important;
}

.cc-settings-acc:hover,
.cc-evidence-acc:hover {
  border-color: var(--cc-border-strong) !important;
}

.cc-step-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin: 8px 0 12px;
}

.cc-step-pill {
  position: relative;
  overflow: hidden;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 6px 12px;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 500;
  border: 1px solid var(--cc-border);
  background: var(--cc-surface-subtle);
  animation: cc-pill-in 260ms var(--cc-ease) calc(var(--i, 0) * 45ms) both;
}

.cc-step-icon,
.cc-svg {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}

.cc-step-running {
  border-color: rgba(34, 197, 94, 0.42);
  background: var(--cc-accent-soft);
  color: var(--cc-accent);
}

.cc-step-running::after {
  content: "";
  position: absolute;
  inset: 0;
  background: linear-gradient(
    105deg,
    transparent 20%,
    rgba(255, 255, 255, 0.22) 50%,
    transparent 80%
  );
  transform: translateX(-100%);
  animation: cc-shimmer 1.6s ease-in-out infinite;
  pointer-events: none;
}

.cc-step-done {
  border-color: rgba(34, 197, 94, 0.36);
  background: var(--cc-accent-soft);
  color: var(--cc-accent);
}

.cc-step-failed {
  border-color: rgba(239, 68, 68, 0.38);
  background: var(--cc-danger-soft);
  color: var(--cc-danger);
}

.cc-step-skipped {
  opacity: 0.68;
}

.cc-step-spinner {
  width: 12px;
  height: 12px;
  border-radius: 999px;
  border: 2px solid currentColor;
  border-right-color: transparent;
  animation: cc-spin 800ms linear infinite;
  flex-shrink: 0;
}

.cc-step-ms {
  opacity: 0.78;
  font-family: "JetBrains Mono", ui-monospace, monospace;
  font-size: 0.72rem;
  font-variant-numeric: tabular-nums;
}

.cc-verdict-bar {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
  margin: 6px 0 14px;
}

@media (max-width: 640px) {
  .gradio-container {
    padding: 14px 12px 44px !important;
  }

  .cc-verdict-bar {
    grid-template-columns: 1fr;
  }
}

.cc-verdict-card {
  display: flex;
  flex-direction: column;
  gap: 5px;
  padding: 13px 15px;
  border-radius: 12px;
  border: 1px solid var(--cc-border);
  background: var(--cc-surface);
  box-shadow: var(--cc-shadow-sm);
  transition: transform 180ms var(--cc-ease), border-color 180ms var(--cc-ease);
  animation: cc-fade-up 340ms var(--cc-ease) calc(var(--i, 0) * 65ms) both;
}

.cc-verdict-card:hover {
  border-color: var(--cc-border-strong);
  transform: translateY(-1px);
}

.cc-verdict-ok {
  border-color: rgba(34, 197, 94, 0.38);
  background: var(--cc-accent-soft);
}

.cc-verdict-warn {
  border-color: rgba(245, 158, 11, 0.4);
  background: var(--cc-warn-soft);
}

.cc-verdict-bad {
  border-color: rgba(239, 68, 68, 0.4);
  background: var(--cc-danger-soft);
}

.cc-verdict-k {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 0.72rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--cc-text-muted);
}

.cc-verdict-v {
  font-size: 1rem;
  font-weight: 650;
  line-height: 1.3;
  font-variant-numeric: tabular-nums;
}

.cc-verdict-ok .cc-verdict-v {
  color: var(--cc-accent);
}

.cc-verdict-warn .cc-verdict-v {
  color: var(--cc-warn);
}

.cc-verdict-bad .cc-verdict-v {
  color: var(--cc-danger);
}

.cc-verdict-sub {
  font-family: "JetBrains Mono", ui-monospace, monospace;
  font-size: 0.72rem;
  color: var(--cc-text-muted);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.cc-meter {
  width: 100%;
  height: 4px;
  margin-top: 2px;
  border-radius: 999px;
  background: rgba(148, 163, 184, 0.24);
  overflow: hidden;
}

.cc-meter-fill {
  height: 100%;
  width: var(--pct, 0%);
  border-radius: 999px;
  background: currentColor;
  color: var(--cc-accent);
  transform-origin: left center;
  animation: cc-meter-grow 520ms var(--cc-ease) 120ms both;
}

.cc-verdict-warn .cc-meter-fill {
  color: var(--cc-warn);
}

.cc-verdict-bad .cc-meter-fill {
  color: var(--cc-danger);
}

.cc-code-wrap {
  border: 1px solid var(--cc-border) !important;
  border-radius: 12px !important;
  overflow: hidden !important;
  box-shadow: var(--cc-shadow-sm) !important;
  margin-bottom: 12px !important;
  animation: cc-fade-up 360ms var(--cc-ease) 100ms both;
}

.cc-answer-card {
  border: 1px solid var(--cc-border) !important;
  border-radius: 14px !important;
  padding: 16px 20px !important;
  background: var(--cc-surface) !important;
  box-shadow: var(--cc-shadow-sm) !important;
  margin-bottom: 12px !important;
  animation: cc-fade-up 380ms var(--cc-ease) 130ms both;
}

.cc-answer-card h3 {
  margin-top: 0 !important;
}

@keyframes cc-fade-up {
  from {
    opacity: 0;
    transform: translateY(8px);
  }
  to {
    opacity: 1;
    transform: none;
  }
}

@keyframes cc-pill-in {
  from {
    opacity: 0;
    transform: translateY(4px) scale(0.96);
  }
  to {
    opacity: 1;
    transform: translateY(0) scale(1);
  }
}

@keyframes cc-spin {
  to {
    transform: rotate(360deg);
  }
}

@keyframes cc-shimmer {
  0% {
    transform: translateX(-100%);
  }
  100% {
    transform: translateX(120%);
  }
}

@keyframes cc-live-pulse {
  0% {
    opacity: 0.75;
    transform: scale(1);
  }
  70%,
  100% {
    opacity: 0;
    transform: scale(2.1);
  }
}

@keyframes cc-meter-grow {
  from {
    transform: scaleX(0);
  }
  to {
    transform: scaleX(1);
  }
}

@media (prefers-reduced-motion: reduce) {
  *,
  *::before,
  *::after {
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.01ms !important;
  }
}
"""


def _build_theme() -> gr.themes.Base:
    return gr.themes.Base(
        primary_hue=gr.themes.colors.emerald,
        neutral_hue=gr.themes.colors.slate,
        font=[gr.themes.GoogleFont("IBM Plex Sans"), "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
    )


def _on_provider_change(
    provider: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str, str, str, str]:
    preset = GRADIO_PROVIDER_PRESETS.get(provider, GRADIO_PROVIDER_PRESETS["hf_local"])
    requires_key = bool(preset["requires_api_key"])
    show_custom_url = provider == "openai_compatible"
    short_label = _PROVIDER_SHORT_LABELS.get(provider, provider)
    return (
        gr.update(label=f"Cài đặt mô hình & BYOK · {short_label}"),
        gr.update(visible=requires_key, value=""),
        gr.update(visible=show_custom_url, value=str(preset.get("base_url") or "")),
        str(preset["default_model"]),
        str(preset["default_critic"]),
        str(preset["default_mode"]),
        (
            "Dùng model built-in `Qwen/Qwen2.5-Coder-1.5B-Instruct` miễn phí trên ZeroGPU "
            "(không cần API Key)."
            if not requires_key
            else "API Key chỉ lưu trong RAM của phiên chạy hiện tại; server không lưu trữ hay ghi log."
        ),
    )


async def _handle_stream_ask(
    prompt: str,
    mode: Literal["auto", "baseline", "fast", "standard", "deep"],
    provider: GradioProviderName,
    model: str,
    critic_model: str,
    api_key: str,
    api_base_url: str,
) -> AsyncIterator[
    tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], str]
]:
    async for steps_html, verdict_html, answer_md, code_str, evidence_md in stream_verified_studio(
        prompt=prompt,
        mode=mode,
        provider=provider,
        model=model,
        critic_model=critic_model,
        api_key=api_key,
        api_base_url=api_base_url or None,
        sandbox_timeout=_SANDBOX_TIMEOUT,
        calibrator=_CALIBRATOR,
    ):
        has_steps = bool(steps_html.strip())
        has_verdict = bool(verdict_html.strip())
        has_ans = bool(answer_md.strip())
        has_code = bool(code_str.strip())
        has_ev = bool(evidence_md.strip())
        yield (
            gr.update(value=steps_html, visible=has_steps),
            gr.update(value=verdict_html, visible=has_verdict),
            gr.update(value=code_str, visible=has_code),
            gr.update(value=answer_md, visible=has_ans),
            gr.update(visible=has_ev, open=has_ev),
            evidence_md,
        )


async def _handle_compare(
    prompt: str,
    verification_mode: Literal["fast", "standard", "deep"],
    provider: GradioProviderName,
    model: str,
    critic_model: str,
    api_key: str,
    api_base_url: str,
) -> tuple[dict[str, Any], dict[str, Any], str, str]:
    baseline_md, verified_md, summary_md = await run_compare_pair(
        prompt=prompt,
        verification_mode=verification_mode,
        provider=provider,
        model=model,
        critic_model=critic_model,
        api_key=api_key,
        api_base_url=api_base_url or None,
        sandbox_timeout=_SANDBOX_TIMEOUT,
        calibrator=_CALIBRATOR,
    )
    has_results = bool(baseline_md.strip() or verified_md.strip())
    return (
        gr.update(value=summary_md, visible=bool(summary_md.strip())),
        gr.update(visible=has_results),
        baseline_md,
        verified_md,
    )


def build_demo() -> gr.Blocks:
    """Construct the minimalist, beginner-friendly Gradio Studio application."""
    default_preset = GRADIO_PROVIDER_PRESETS["hf_local"]
    cal_label = "Calibrator v1" if _CALIBRATOR is not None else "Rule-based"

    with gr.Blocks(
        theme=_build_theme(),
        css=_CUSTOM_CSS,
        title="Calibrated Consensus Studio",
    ) as demo:
        gr.HTML(
            '<header class="cc-header">'
            '<div class="cc-brand-left">'
            '<span class="cc-logo-mark" aria-hidden="true">'
            '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" '
            'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
            '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
            '<path d="m9 12 2 2 4-4"/>'
            "</svg>"
            "</span>"
            "<div>"
            '<h1 class="cc-brand-title">Calibrated Consensus</h1>'
            '<p class="cc-brand-sub">'
            "Kiểm chứng câu trả lời AI bằng API Inspector và chạy thử code Python thật trong Sandbox."
            "</p>"
            "</div>"
            "</div>"
            '<div class="cc-badges">'
            '<span class="cc-badge cc-badge-accent">'
            '<span class="cc-live-dot" aria-hidden="true"></span>'
            "ZeroGPU Free"
            "</span>"
            f'<span class="cc-badge">{cal_label}</span>'
            "</div>"
            "</header>"
        )

        with gr.Tabs():
            with gr.Tab("Kiểm chứng"):
                with gr.Column(elem_classes=["cc-composer"]):
                    ask_prompt = gr.Textbox(
                        show_label=False,
                        container=False,
                        lines=3,
                        max_lines=10,
                        autofocus=True,
                        placeholder=(
                            "Ví dụ: Viết đoạn code Python tính giai thừa và kiểm tra n = 0, "
                            "hoặc hỏi về một hàm thư viện Python..."
                        ),
                    )
                    with gr.Row(elem_classes=["cc-composer-bar"]):
                        mode_dd = gr.Radio(
                            show_label=False,
                            container=False,
                            choices=_MODE_CHOICES,
                            value=str(default_preset["default_mode"]),
                            interactive=True,
                            elem_classes=["cc-mode-radio"],
                            scale=4,
                        )
                        ask_btn = gr.Button(
                            "Kiểm chứng",
                            variant="primary",
                            scale=1,
                            elem_classes=["cc-primary-btn"],
                        )

                with gr.Row(elem_classes=["cc-chips"]):
                    ex1_btn = gr.Button(
                        "Viết code + Chạy Sandbox (giai thừa)",
                        size="sm",
                        variant="secondary",
                        elem_classes=["cc-chip-btn"],
                    )
                    ex2_btn = gr.Button(
                        "Bắt lỗi AI bịa API (os.path.safe_join)",
                        size="sm",
                        variant="secondary",
                        elem_classes=["cc-chip-btn"],
                    )
                    ex3_btn = gr.Button(
                        "Hỏi tham số stdlib (json.dumps)",
                        size="sm",
                        variant="secondary",
                        elem_classes=["cc-chip-btn"],
                    )

                with gr.Accordion(
                    f"Cài đặt mô hình & BYOK · {_PROVIDER_SHORT_LABELS['hf_local']}",
                    open=False,
                    elem_classes=["cc-settings-acc"],
                ) as settings_acc:
                    provider_dd = gr.Radio(
                        label="Nhà cung cấp (Provider)",
                        choices=_PROVIDER_CHOICES,
                        value="hf_local",
                        interactive=True,
                        elem_classes=["cc-mode-radio"],
                    )
                    with gr.Row():
                        model_tb = gr.Textbox(
                            label="Agent A (Generator)",
                            value=str(default_preset["default_model"]),
                        )
                        critic_tb = gr.Textbox(
                            label="Agent B (Critic / Referee)",
                            value=str(default_preset["default_critic"]),
                        )
                    with gr.Row():
                        api_key_tb = gr.Textbox(
                            label="API Key (BYOK)",
                            type="password",
                            placeholder="Dán OpenRouter / Groq / Gemini API Key...",
                            visible=False,
                        )
                        base_url_tb = gr.Textbox(
                            label="Custom Base URL",
                            placeholder="https://api.example.com/v1",
                            visible=False,
                        )
                    provider_note = gr.Markdown(
                        "Dùng model built-in `Qwen/Qwen2.5-Coder-1.5B-Instruct` miễn phí trên ZeroGPU "
                        "(không cần API Key)."
                    )

                steps_html = gr.HTML(visible=False)
                verdict_html = gr.HTML(visible=False)
                code_out = gr.Code(
                    label="Mã Python đã kiểm chứng",
                    language="python",
                    interactive=False,
                    visible=False,
                    elem_classes=["cc-code-wrap"],
                )
                answer_md = gr.Markdown(visible=False, elem_classes=["cc-answer-card"])
                with gr.Accordion(
                    "Kết quả Sandbox & Kiểm tra API",
                    open=True,
                    visible=False,
                    elem_classes=["cc-evidence-acc"],
                ) as evidence_acc:
                    evidence_md = gr.Markdown()

                provider_dd.change(
                    fn=_on_provider_change,
                    inputs=[provider_dd],
                    outputs=[
                        settings_acc,
                        api_key_tb,
                        base_url_tb,
                        model_tb,
                        critic_tb,
                        mode_dd,
                        provider_note,
                    ],
                )

                ex1_btn.click(
                    fn=lambda: (
                        "Viết đoạn code Python tính giai thừa và kiểm tra các trường hợp biên "
                        "như n = 0 hoặc số âm."
                    ),
                    outputs=[ask_prompt],
                )
                ex2_btn.click(
                    fn=lambda: "Hãy viết ví dụ dùng `os.path.safe_join` trong thư viện chuẩn Python.",
                    outputs=[ask_prompt],
                )
                ex3_btn.click(
                    fn=lambda: "Trong Python, tham số `default` của `json.dumps` dùng để làm gì?",
                    outputs=[ask_prompt],
                )

                ask_btn.click(
                    fn=_handle_stream_ask,
                    inputs=[
                        ask_prompt,
                        mode_dd,
                        provider_dd,
                        model_tb,
                        critic_tb,
                        api_key_tb,
                        base_url_tb,
                    ],
                    outputs=[
                        steps_html,
                        verdict_html,
                        code_out,
                        answer_md,
                        evidence_acc,
                        evidence_md,
                    ],
                )

            with gr.Tab("So sánh Baseline"):
                with gr.Column(elem_classes=["cc-composer"]):
                    cmp_prompt = gr.Textbox(
                        show_label=False,
                        container=False,
                        lines=3,
                        max_lines=10,
                        placeholder="Nhập prompt để đối chiếu trực tiếp AI thường (Baseline) vs AI có kiểm chứng...",
                    )
                    with gr.Row(elem_classes=["cc-composer-bar"]):
                        cmp_mode = gr.Radio(
                            show_label=False,
                            container=False,
                            choices=[
                                ("Tiêu chuẩn", "standard"),
                                ("Nhanh", "fast"),
                                ("Tranh luận 2 AI", "deep"),
                            ],
                            value="standard",
                            interactive=True,
                            elem_classes=["cc-mode-radio"],
                            scale=4,
                        )
                        cmp_btn = gr.Button(
                            "So sánh",
                            variant="primary",
                            scale=1,
                            elem_classes=["cc-primary-btn"],
                        )

                cmp_summary_md = gr.Markdown(visible=False)
                with gr.Row(visible=False) as cmp_row:
                    cmp_baseline_md = gr.Markdown(elem_classes=["cc-answer-card"])
                    cmp_verified_md = gr.Markdown(elem_classes=["cc-answer-card"])

                cmp_btn.click(
                    fn=_handle_compare,
                    inputs=[
                        cmp_prompt,
                        cmp_mode,
                        provider_dd,
                        model_tb,
                        critic_tb,
                        api_key_tb,
                        base_url_tb,
                    ],
                    outputs=[cmp_summary_md, cmp_row, cmp_baseline_md, cmp_verified_md],
                )

    demo.queue(default_concurrency_limit=1, max_size=12)
    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
    )
