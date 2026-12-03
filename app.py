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
    ("Tiêu chuẩn · Kiểm chứng + Sandbox (Khuyên dùng)", "standard"),
    ("Nhanh · 1 AI + Sandbox", "fast"),
    ("Tranh luận 2 AI · Chặt chẽ nhất", "deep"),
    ("Tự động · Chọn nhanh hoặc chặt", "auto"),
    ("Không kiểm chứng (Baseline)", "baseline"),
]

_CUSTOM_CSS = """
:root {
  color-scheme: light dark;
  --cc-border: rgba(113, 113, 122, 0.22);
  --cc-surface: rgba(255, 255, 255, 0.72);
  --cc-surface-subtle: rgba(244, 244, 245, 0.78);
  --cc-text-muted: #52525b;
  --cc-accent: #4f46e5;
  --cc-accent-soft: rgba(79, 70, 229, 0.1);
}

.dark {
  --cc-border: rgba(161, 161, 170, 0.22);
  --cc-surface: rgba(24, 24, 27, 0.72);
  --cc-surface-subtle: rgba(39, 39, 42, 0.7);
  --cc-text-muted: #a1a1aa;
  --cc-accent: #818cf8;
  --cc-accent-soft: rgba(129, 140, 248, 0.14);
}

@media (prefers-color-scheme: dark) {
  :root {
    --cc-border: rgba(161, 161, 170, 0.22);
    --cc-surface: rgba(24, 24, 27, 0.72);
    --cc-surface-subtle: rgba(39, 39, 42, 0.7);
    --cc-text-muted: #a1a1aa;
    --cc-accent: #818cf8;
    --cc-accent-soft: rgba(129, 140, 248, 0.14);
  }
}

.gradio-container {
  max-width: 920px !important;
  margin: 0 auto !important;
  padding: 24px 18px 56px !important;
}

footer {
  display: none !important;
}

.cc-header {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 4px 2px 16px;
  margin-bottom: 12px;
  border-bottom: 1px solid var(--cc-border);
}

.cc-brand-title {
  margin: 0;
  font-size: 1.35rem;
  font-weight: 650;
  letter-spacing: -0.02em;
  line-height: 1.2;
}

.cc-brand-sub {
  margin: 4px 0 0;
  font-size: 0.88rem;
  color: var(--cc-text-muted);
}

.cc-badges {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.cc-badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 0.75rem;
  font-weight: 500;
  border: 1px solid var(--cc-border);
  background: var(--cc-surface-subtle);
  color: var(--cc-text-muted);
}

.cc-badge-accent {
  border-color: rgba(79, 70, 229, 0.28);
  background: var(--cc-accent-soft);
  color: var(--cc-accent);
}

.cc-composer {
  border: 1px solid var(--cc-border) !important;
  border-radius: 14px !important;
  padding: 12px 14px !important;
  background: var(--cc-surface) !important;
  gap: 10px !important;
}

.cc-composer textarea {
  resize: vertical !important;
  border: none !important;
  box-shadow: none !important;
  background: transparent !important;
  font-size: 0.96rem !important;
  line-height: 1.55 !important;
  padding: 4px 2px !important;
}

.cc-composer textarea:focus {
  outline: none !important;
}

.cc-composer-bar {
  align-items: center !important;
  justify-content: space-between !important;
  gap: 10px !important;
  padding-top: 8px;
  border-top: 1px solid var(--cc-border);
}

.cc-chips {
  gap: 8px !important;
  margin: 10px 0 12px !important;
}

.cc-chip-btn {
  border-radius: 999px !important;
  font-size: 0.8rem !important;
  font-weight: 500 !important;
  border: 1px solid var(--cc-border) !important;
  background: var(--cc-surface-subtle) !important;
}

.cc-settings-acc,
.cc-evidence-acc {
  border: 1px solid var(--cc-border) !important;
  border-radius: 12px !important;
  margin-bottom: 12px !important;
}

.cc-step-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin: 8px 0 12px;
}

.cc-step-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 5px 11px;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 500;
  border: 1px solid var(--cc-border);
  background: var(--cc-surface-subtle);
}

.cc-step-running {
  border-color: rgba(79, 70, 229, 0.35);
  background: var(--cc-accent-soft);
  color: var(--cc-accent);
}

.cc-step-done {
  border-color: rgba(16, 185, 129, 0.35);
  background: rgba(16, 185, 129, 0.1);
  color: #059669;
}

.dark .cc-step-done {
  color: #34d399;
}

.cc-step-failed {
  border-color: rgba(239, 68, 68, 0.35);
  background: rgba(239, 68, 68, 0.1);
  color: #dc2626;
}

.dark .cc-step-failed {
  color: #f87171;
}

.cc-step-skipped {
  opacity: 0.72;
}

.cc-step-dot {
  width: 7px;
  height: 7px;
  border-radius: 999px;
  background: currentColor;
  animation: cc-pulse 1.1s ease-in-out infinite;
}

.cc-step-ms {
  opacity: 0.75;
  font-variant-numeric: tabular-nums;
}

@keyframes cc-pulse {
  0%, 100% { opacity: 1; }
  50% { opacity: 0.35; }
}

.cc-verdict-bar {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
  margin: 6px 0 14px;
}

@media (max-width: 640px) {
  .cc-verdict-bar {
    grid-template-columns: 1fr;
  }
}

.cc-verdict-card {
  display: flex;
  flex-direction: column;
  gap: 3px;
  padding: 12px 14px;
  border-radius: 12px;
  border: 1px solid var(--cc-border);
  background: var(--cc-surface-subtle);
}

.cc-verdict-ok {
  border-color: rgba(16, 185, 129, 0.36);
  background: rgba(16, 185, 129, 0.08);
}

.cc-verdict-warn {
  border-color: rgba(245, 158, 11, 0.38);
  background: rgba(245, 158, 11, 0.09);
}

.cc-verdict-bad {
  border-color: rgba(239, 68, 68, 0.38);
  background: rgba(239, 68, 68, 0.09);
}

.cc-verdict-k {
  font-size: 0.74rem;
  font-weight: 500;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--cc-text-muted);
}

.cc-verdict-v {
  font-size: 0.98rem;
  font-weight: 650;
}

.cc-verdict-ok .cc-verdict-v {
  color: #059669;
}

.dark .cc-verdict-ok .cc-verdict-v {
  color: #34d399;
}

.cc-verdict-warn .cc-verdict-v {
  color: #b45309;
}

.dark .cc-verdict-warn .cc-verdict-v {
  color: #fbbf24;
}

.cc-verdict-bad .cc-verdict-v {
  color: #dc2626;
}

.dark .cc-verdict-bad .cc-verdict-v {
  color: #f87171;
}

.cc-verdict-sub {
  font-size: 0.74rem;
  color: var(--cc-text-muted);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.cc-answer-card {
  border: 1px solid var(--cc-border) !important;
  border-radius: 14px !important;
  padding: 18px 20px !important;
  background: var(--cc-surface) !important;
  margin-bottom: 12px !important;
}

.cc-answer-card h3 {
  margin-top: 0 !important;
}
"""


def _build_theme() -> gr.themes.Base:
    return gr.themes.Base(
        primary_hue=gr.themes.colors.indigo,
        neutral_hue=gr.themes.colors.zinc,
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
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
            "<div>"
            '<h1 class="cc-brand-title">Calibrated Consensus</h1>'
            '<p class="cc-brand-sub">'
            "Kiểm chứng câu trả lời AI bằng API Inspector và chạy thử code Python thật trong Sandbox."
            "</p>"
            "</div>"
            '<div class="cc-badges">'
            '<span class="cc-badge cc-badge-accent">ZeroGPU Free</span>'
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
                        mode_dd = gr.Dropdown(
                            show_label=False,
                            container=False,
                            choices=_MODE_CHOICES,
                            value=str(default_preset["default_mode"]),
                            scale=3,
                        )
                        ask_btn = gr.Button(
                            "Kiểm chứng",
                            variant="primary",
                            scale=1,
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
                    provider_dd = gr.Dropdown(
                        label="Nhà cung cấp (Provider)",
                        choices=_PROVIDER_CHOICES,
                        value="hf_local",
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
                        cmp_mode = gr.Dropdown(
                            show_label=False,
                            container=False,
                            choices=[
                                ("Tiêu chuẩn · Sandbox + Critic", "standard"),
                                ("Nhanh · Sandbox", "fast"),
                                ("Tranh luận 2 AI · Chặt chẽ nhất", "deep"),
                            ],
                            value="standard",
                            scale=3,
                        )
                        cmp_btn = gr.Button("So sánh", variant="primary", scale=1)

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
