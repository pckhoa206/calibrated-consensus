"""Gradio entrypoint for free Hugging Face Spaces deployment (ZeroGPU + BYOK Cloud)."""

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
    stream_verified_run,
)
from verified_ai.llm.providers import GRADIO_PROVIDER_PRESETS

_CALIBRATOR = load_default_calibrator()
_SANDBOX_TIMEOUT = float(os.getenv("SANDBOX_TIMEOUT_SECONDS", "8"))

_PROVIDER_CHOICES: list[tuple[str, str]] = [
    (str(meta["label"]), key) for key, meta in GRADIO_PROVIDER_PRESETS.items()
]

_MODE_CHOICES: list[tuple[str, str]] = [
    ("Standard (1 Agent + Sandbox + Critic)", "standard"),
    ("Fast (1 Agent + Sandbox)", "fast"),
    ("Deep Debate (2 Agent Cross-Test + Trọng tài)", "deep"),
    ("Auto (Tự chọn Fast / Deep)", "auto"),
    ("Baseline (1 Agent, không kiểm chứng)", "baseline"),
]


def _on_provider_change(
    provider: str,
) -> tuple[dict[str, Any], dict[str, Any], str, str, str, str]:
    preset = GRADIO_PROVIDER_PRESETS.get(provider, GRADIO_PROVIDER_PRESETS["hf_local"])
    requires_key = bool(preset["requires_api_key"])
    show_custom_url = provider == "openai_compatible"
    return (
        gr.update(visible=requires_key, value=""),
        gr.update(visible=show_custom_url, value=str(preset.get("base_url") or "")),
        str(preset["default_model"]),
        str(preset["default_critic"]),
        str(preset["default_mode"]),
        (
            "💡 *Đang dùng model built-in `Qwen/Qwen2.5-Coder-1.5B-Instruct` miễn phí trên ZeroGPU "
            "(lần đầu chạy sẽ khởi tạo/tải weight nhanh trên GPU; không cần API Key).*"
            if not requires_key
            else "🔑 *API Key chỉ tồn tại trong phiên chạy hiện tại trên RAM; server không lưu hoặc ghi log.*"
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
) -> AsyncIterator[tuple[str, str, str, str]]:
    async for steps_md, answer_md, code_str, evidence_md in stream_verified_run(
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
        yield steps_md, answer_md, code_str, evidence_md


async def _handle_compare(
    prompt: str,
    verification_mode: Literal["fast", "standard", "deep"],
    provider: GradioProviderName,
    model: str,
    critic_model: str,
    api_key: str,
    api_base_url: str,
) -> tuple[str, str, str]:
    return await run_compare_pair(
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


def build_demo() -> gr.Blocks:
    """Construct the Gradio Blocks application for Calibrated Consensus Studio."""
    default_preset = GRADIO_PROVIDER_PRESETS["hf_local"]
    cal_badge = "Bật (`calibrator_v1.json`)" if _CALIBRATOR is not None else "Rule-based"

    with gr.Blocks(
        theme=gr.themes.Soft(),
        title="Calibrated Consensus Studio",
    ) as demo:
        gr.Markdown(
            "# 🛡️ Calibrated Consensus Studio\n"
            "Trợ lý AI đa agent tự kiểm chứng cho lập trình viên Python: "
            "**API Inspector (AST + `inspect`) → Subprocess Sandbox (`python -I`, timeout, `rlimit`) "
            "→ Conditional Debate → Calibrator** "
            f"(Hiệu chuẩn hiện tại: `{cal_badge}`)."
        )

        with gr.Accordion("⚙️ Cấu hình Nhà cung cấp LLM & Chế độ Kiểm chứng", open=True):
            with gr.Row():
                provider_dd = gr.Dropdown(
                    label="Nhà cung cấp (Provider)",
                    choices=_PROVIDER_CHOICES,
                    value="hf_local",
                    scale=2,
                )
                mode_dd = gr.Dropdown(
                    label="Chế độ kiểm chứng",
                    choices=_MODE_CHOICES,
                    value=str(default_preset["default_mode"]),
                    scale=2,
                )
            with gr.Row():
                model_tb = gr.Textbox(
                    label="Model Agent A (Generator)",
                    value=str(default_preset["default_model"]),
                    info="Built-in ZeroGPU gợi ý: Qwen/Qwen2.5-Coder-1.5B-Instruct hoặc 0.5B-Instruct",
                )
                critic_tb = gr.Textbox(
                    label="Model Agent B (Critic / Referee)",
                    value=str(default_preset["default_critic"]),
                    info="BYOK nên chọn 2 model khác họ (vd: Qwen + Gemma/Llama/Gemini)",
                )
            with gr.Row():
                api_key_tb = gr.Textbox(
                    label="API Key (BYOK — gửi trực tiếp trên RAM, không lưu trữ)",
                    type="password",
                    placeholder="Dán OpenRouter / Groq / Gemini API Key...",
                    visible=False,
                )
                base_url_tb = gr.Textbox(
                    label="Custom OpenAI-Compatible Base URL",
                    placeholder="https://api.example.com/v1",
                    visible=False,
                )
            provider_note = gr.Markdown(
                "💡 *Đang dùng model built-in `Qwen/Qwen2.5-Coder-1.5B-Instruct` miễn phí trên ZeroGPU "
                "(lần đầu chạy sẽ khởi tạo/tải weight nhanh trên GPU; không cần API Key).*"
            )

        provider_dd.change(
            fn=_on_provider_change,
            inputs=[provider_dd],
            outputs=[api_key_tb, base_url_tb, model_tb, critic_tb, mode_dd, provider_note],
        )

        with gr.Tabs():
            with gr.Tab("🔎 Hỏi & Kiểm chứng (Live Stream)"):
                ask_prompt = gr.Textbox(
                    label="Câu hỏi / Yêu cầu viết hàm Python",
                    lines=4,
                    placeholder=(
                        "Ví dụ: Viết hàm `merge_intervals(intervals)` gộp các khoảng chồng lấn "
                        "hoặc hỏi về một API Python..."
                    ),
                )
                with gr.Row():
                    ex1_btn = gr.Button("🪤 Thử bẫy API giả (os.path.safe_join)", size="sm")
                    ex2_btn = gr.Button("🧪 Thử viết hàm + Sandbox", size="sm")
                    ex3_btn = gr.Button("📚 Thử câu hỏi stdlib (json.dumps)", size="sm")
                    ask_btn = gr.Button("🚀 Chạy Kiểm chứng", variant="primary")

                steps_md = gr.Markdown(label="Tiến trình Pipeline (Live)")
                with gr.Row():
                    with gr.Column(scale=3):
                        answer_md = gr.Markdown(label="Câu trả lời & Độ tin cậy")
                        code_out = gr.Code(
                            label="Code Python đã kiểm chứng",
                            language="python",
                            interactive=False,
                        )
                    with gr.Column(scale=2):
                        evidence_md = gr.Markdown(label="Bằng chứng Sandbox & API Inspector")

                ex1_btn.click(
                    fn=lambda: "Hãy viết ví dụ dùng `os.path.safe_join` trong thư viện chuẩn Python.",
                    outputs=[ask_prompt],
                )
                ex2_btn.click(
                    fn=lambda: (
                        "Viết hàm Python `flatten_unique(items: list[list[int]]) -> list[int]` "
                        "trả về danh sách phẳng đã loại trùng và giữ nguyên thứ tự xuất hiện."
                    ),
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
                    outputs=[steps_md, answer_md, code_out, evidence_md],
                )

            with gr.Tab("⚖️ So sánh Baseline vs Verified Consensus"):
                cmp_prompt = gr.Textbox(
                    label="Prompt so sánh trực tiếp",
                    lines=4,
                    placeholder="Nhập câu hỏi bẫy hoặc yêu cầu viết code để so sánh trước/sau kiểm chứng...",
                )
                with gr.Row():
                    cmp_mode = gr.Dropdown(
                        label="Chế độ Verified bên phải",
                        choices=[
                            ("Standard", "standard"),
                            ("Fast", "fast"),
                            ("Deep Debate", "deep"),
                        ],
                        value="standard",
                    )
                    cmp_btn = gr.Button("⚖️ So sánh trực tiếp", variant="primary")

                cmp_summary_md = gr.Markdown()
                with gr.Row():
                    cmp_baseline_md = gr.Markdown(label="Single-Agent Baseline")
                    cmp_verified_md = gr.Markdown(label="Verified Consensus")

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
                    outputs=[cmp_baseline_md, cmp_verified_md, cmp_summary_md],
                )

    demo.queue(default_concurrency_limit=1, max_size=12)
    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
    )
