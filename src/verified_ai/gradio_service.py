"""Pure Python service layer connecting Gradio UI to the Verified AI pipeline."""

from __future__ import annotations

import asyncio
import html
import inspect
import logging
import os
import time
import uuid
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any, Literal

import httpx

from verified_ai.agents import MultiAgentConsensus, SingleAgentBaseline
from verified_ai.eval.calibrator import LearnedCalibrator
from verified_ai.llm import (
    HuggingFaceLocalClient,
    LLMClient,
    OpenAICompatibleClient,
)
from verified_ai.llm.hf_local import DEFAULT_HF_LOCAL_MODEL
from verified_ai.llm.providers import (
    GRADIO_PROVIDER_PRESETS,
    scrub_secret,
    validate_and_resolve_cloud_base_url,
)
from verified_ai.schemas import ConfidenceLevel, VerificationMode, VerifiedResponse

logger = logging.getLogger(__name__)

GradioProviderName = Literal[
    "hf_local", "openrouter", "groq", "gemini", "openai_compatible"
]
ClientFactory = Callable[[str], LLMClient]
CloudClientFactory = Callable[[str, str, str, str], LLMClient]
HFLoader = Callable[[str], tuple[Any, Any]]

_DEFAULT_CALIBRATOR_CANDIDATES = (
    Path("data/models/calibrator_v1.json"),
    Path(__file__).resolve().parents[2] / "data" / "models" / "calibrator_v1.json",
)
_MAX_PROMPT_CHARS = 12_000

_STEP_STATUS_ICONS: dict[str, str] = {
    "running": "⏳",
    "done": "✅",
    "failed": "❌",
    "skipped": "⏭️",
}

_CONFIDENCE_BADGES: dict[ConfidenceLevel, str] = {
    ConfidenceLevel.VERIFIED: "✅ VERIFIED",
    ConfidenceLevel.PARTIAL: "⚠️ PARTIAL",
    ConfidenceLevel.UNVERIFIED: "🛑 UNVERIFIED",
}


def load_default_calibrator() -> LearnedCalibrator | None:
    """Load the Logistic Calibrator from `CALIBRATOR_PATH` or default model path."""
    env_path = os.getenv("CALIBRATOR_PATH", "").strip()
    candidates = [Path(env_path)] if env_path else list(_DEFAULT_CALIBRATOR_CANDIDATES)
    for path in candidates:
        if path.is_file():
            try:
                return LearnedCalibrator.load(path)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to load calibrator from %s: %s", path, exc)
    return None


def _select_auto_mode(prompt: str) -> VerificationMode:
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


def build_gradio_client_factory(
    provider: GradioProviderName,
    *,
    api_key: str = "",
    api_base_url: str | None = None,
    hf_loader: HFLoader | None = None,
    cloud_client_factory: CloudClientFactory | None = None,
) -> ClientFactory:
    """Build a model factory for Built-in CPU Hugging Face or BYOK cloud APIs."""
    if provider == "hf_local":

        def _hf_factory(model_name: str) -> LLMClient:
            chosen = (model_name or DEFAULT_HF_LOCAL_MODEL).strip()
            return HuggingFaceLocalClient(model=chosen, model_loader=hf_loader)

        return _hf_factory

    cleaned_key = api_key.strip()
    if not cleaned_key:
        raise ValueError(
            "Vui lòng nhập API Key cho nhà cung cấp cloud, "
            "hoặc chọn chế độ Built-in CPU miễn phí."
        )

    base_url = validate_and_resolve_cloud_base_url(provider, api_base_url)

    if cloud_client_factory is not None:

        def _injected_cloud_factory(model_name: str) -> LLMClient:
            return cloud_client_factory(provider, model_name, cleaned_key, base_url)

        return _injected_cloud_factory

    extra_headers = {"X-Title": "Calibrated Consensus"} if provider == "openrouter" else None

    def _default_cloud_factory(model_name: str) -> LLMClient:
        preset = GRADIO_PROVIDER_PRESETS.get(provider, {})
        fallback_model = str(preset.get("default_model") or "gpt-4o-mini")
        return OpenAICompatibleClient(
            model=(model_name or fallback_model).strip(),
            api_key=cleaned_key,
            base_url=base_url,
            extra_headers=extra_headers,
        )

    return _default_cloud_factory


def format_steps_markdown(steps: list[dict[str, Any]]) -> str:
    """Render live pipeline step events as clean Markdown."""
    if not steps:
        return "⏳ Đang khởi tạo quy trình kiểm chứng..."

    lines = ["| Trạng thái | Công đoạn | Thời gian | Chi tiết |", "| :---: | :--- | :---: | :--- |"]
    for step in steps:
        status = str(step.get("status", "running"))
        icon = _STEP_STATUS_ICONS.get(status, "•")
        label = str(step.get("label") or step.get("node") or "Step")
        ms = step.get("ms")
        ms_str = f"`{float(ms):.0f} ms`" if isinstance(ms, (int, float)) else "—"
        detail = str(step.get("detail") or "").replace("\n", " ")
        lines.append(f"| {icon} | **{label}** | {ms_str} | {detail} |")
    return "\n".join(lines)


def format_steps_html(steps: list[dict[str, Any]]) -> str:
    """Render live pipeline step events as compact, XSS-safe horizontal HTML pills."""
    if not steps:
        return (
            '<div class="cc-step-bar">'
            '<span class="cc-step-pill cc-step-running">'
            '<span class="cc-step-dot"></span>'
            '<span class="cc-step-label">Đang khởi tạo pipeline...</span>'
            "</span>"
            "</div>"
        )

    valid_statuses = {"running", "done", "failed", "skipped"}
    glyphs = {"running": "•", "done": "✓", "failed": "×", "skipped": "–"}
    pills: list[str] = []
    for step in steps:
        raw_status = str(step.get("status", "running")).lower()
        status = raw_status if raw_status in valid_statuses else "running"
        glyph = glyphs.get(status, "•")
        label = html.escape(str(step.get("label") or step.get("node") or "Step"), quote=True)
        detail = html.escape(
            str(step.get("detail") or "").replace("\n", " ").strip(), quote=True
        )
        ms = step.get("ms")
        ms_html = (
            f'<span class="cc-step-ms">{html.escape(f"{float(ms):.0f}ms", quote=True)}</span>'
            if isinstance(ms, (int, float))
            else ""
        )
        title_attr = f' title="{detail}"' if detail else ""
        icon_el = (
            '<span class="cc-step-dot"></span>'
            if status == "running"
            else f'<span class="cc-step-icon">{glyph}</span>'
        )
        pills.append(
            f'<span class="cc-step-pill cc-step-{status}"{title_attr}>'
            f"{icon_el}"
            f'<span class="cc-step-label">{label}</span>'
            f"{ms_html}"
            "</span>"
        )
    return f'<div class="cc-step-bar">{"".join(pills)}</div>'


def format_verified_response(resp: VerifiedResponse) -> tuple[str, str, str]:
    """Format a `VerifiedResponse` into `(answer_md, code_str, evidence_md)`."""
    badge = _CONFIDENCE_BADGES.get(resp.confidence, str(resp.confidence.value).upper())
    models_used = list(dict.fromkeys(u.model for u in resp.usage if u.model))
    latency_str = (
        f"{resp.total_latency_ms / 1000.0:.2f}s"
        if resp.total_latency_ms is not None
        else "N/A"
    )
    summary_line = (
        f"\n> {resp.verification_summary}\n" if resp.verification_summary.strip() else "\n"
    )
    header = (
        f"### {badge} · Điểm tin cậy: `{resp.confidence_score:.2f}`\n"
        f"**Model:** `{', '.join(models_used) or 'N/A'}` · "
        f"**Độ trễ:** `{latency_str}`"
        f"{summary_line}\n---\n\n"
    )
    answer_text = resp.answer.strip() if resp.answer else "_Không có nội dung trả lời._"
    answer_md = header + answer_text

    code_str = resp.code or ""

    ev_parts: list[str] = []
    if resp.execution_result is not None:
        ex = resp.execution_result
        sb_icon = "✅ PASS" if ex.passed else f"❌ FAIL (exit={ex.exit_code})"
        ev_parts.append(f"#### Sandbox Python (`{ex.duration_ms:.1f} ms`): {sb_icon}")
        if ex.stdout.strip():
            ev_parts.append(f"**stdout:**\n```text\n{ex.stdout.strip()}\n```")
        if ex.stderr.strip():
            ev_parts.append(f"**stderr:**\n```text\n{ex.stderr.strip()}\n```")
    else:
        ev_parts.append("#### Sandbox Python: ⏭️ Không có code thực thi")

    if resp.claims:
        ev_parts.append("\n#### Kiểm chứng API & Nguồn (`api_inspector` / `claims`)")
        for claim in resp.claims:
            status_val = claim.status.value
            c_icon = "✅" if status_val == "verified" else "⚠️" if status_val == "unverified" else "❌"
            src = f" (`{claim.source}`)" if claim.source else ""
            ev_parts.append(f"- {c_icon} **{claim.text}**{src}")

    if resp.disagreements:
        ev_parts.append("\n#### Điểm bất đồng giữa các Agent")
        for item in resp.disagreements:
            ev_parts.append(f"- ⚠️ {item}")

    if resp.untested_areas:
        ev_parts.append("\n#### Phần chưa được kiểm chứng")
        for area in resp.untested_areas:
            ev_parts.append(f"- {area}")

    if resp.usage:
        prompt_t = sum(u.prompt_tokens for u in resp.usage)
        comp_t = sum(u.completion_tokens for u in resp.usage)
        ev_parts.append(
            f"\n#### Thống kê tài nguyên\n"
            f"- Lượt gọi LLM: `{len(resp.usage)}` · Tokens: `{prompt_t} in / {comp_t} out`"
        )

    evidence_md = "\n".join(ev_parts)
    return answer_md, code_str, evidence_md


def _format_user_error(exc: Exception, *, provider: str, api_key: str) -> str:
    """Convert any runtime exception into a safe user-facing message without leaking secrets."""
    if isinstance(exc, ValueError):
        return f"⚠️ **Dữ liệu không hợp lệ:** {scrub_secret(str(exc), api_key)}"

    if isinstance(exc, httpx.HTTPStatusError):
        scrubbed = scrub_secret(str(exc), api_key)
        logger.warning("Gradio upstream HTTP error (provider=%s): %s", provider, scrubbed)
        if exc.response.status_code in {401, 403}:
            return "❌ **API Key không hợp lệ hoặc bị từ chối bởi nhà cung cấp.**"
        if exc.response.status_code == 429:
            return "⏳ **Nhà cung cấp đang giới hạn tần suất (429). Vui lòng thử lại sau.**"
        return "❌ **Không kết nối được tới nhà cung cấp LLM. Vui lòng thử lại sau.**"

    if isinstance(exc, (httpx.HTTPError, OSError)):
        scrubbed = scrub_secret(str(exc), api_key)
        logger.warning("Gradio network error (provider=%s): %s", provider, scrubbed)
        return "❌ **Lỗi kết nối tới dịch vụ LLM. Vui lòng kiểm tra cấu hình hoặc thử lại sau.**"

    error_id = uuid.uuid4().hex[:8]
    logger.exception(
        "Gradio unhandled error [%s] (provider=%s): %s",
        error_id,
        provider,
        scrub_secret(str(exc), api_key),
    )
    return (
        f"❌ **Lỗi máy chủ nội bộ (mã tham chiếu: `{error_id}`).** "
        "Vui lòng thử lại sau."
    )


def _build_consensus_runner(
    *,
    factory: ClientFactory,
    mode: VerificationMode,
    model: str,
    critic_model: str | None,
    sandbox_timeout: float,
    calibrator: LearnedCalibrator | None,
) -> MultiAgentConsensus:
    gen_client = factory(model)
    if mode == VerificationMode.FAST:
        critic_client = gen_client
    else:
        critic_name = (critic_model or "").strip() or model
        critic_client = gen_client if critic_name == model else factory(critic_name)
    return MultiAgentConsensus(
        gen_client,
        critic_client,
        mode=mode,
        sandbox_timeout=sandbox_timeout,
        calibrator=calibrator,
    )


async def stream_verified_run(
    *,
    prompt: str,
    mode: Literal["auto", "baseline", "fast", "standard", "deep"] = "standard",
    provider: GradioProviderName = "hf_local",
    model: str = DEFAULT_HF_LOCAL_MODEL,
    critic_model: str | None = None,
    api_key: str = "",
    api_base_url: str | None = None,
    sandbox_timeout: float = 8.0,
    calibrator: LearnedCalibrator | None = None,
    hf_loader: HFLoader | None = None,
    cloud_client_factory: CloudClientFactory | None = None,
    steps_format: Literal["markdown", "html"] = "markdown",
) -> AsyncIterator[tuple[str, str, str, str]]:
    """Run Baseline or MultiAgentConsensus and yield `(steps, answer_md, code, evidence_md)`."""
    render_steps = format_steps_html if steps_format == "html" else format_steps_markdown
    cleaned_prompt = prompt.strip()
    if not cleaned_prompt:
        yield ("", "⚠️ **Vui lòng nhập câu hỏi hoặc yêu cầu viết hàm Python.**", "", "")
        return
    if len(cleaned_prompt) > _MAX_PROMPT_CHARS:
        yield ("", f"⚠️ **Prompt vượt quá giới hạn {_MAX_PROMPT_CHARS} ký tự.**", "", "")
        return

    try:
        factory = build_gradio_client_factory(
            provider,
            api_key=api_key,
            api_base_url=api_base_url,
            hf_loader=hf_loader,
            cloud_client_factory=cloud_client_factory,
        )
    except ValueError as exc:
        yield ("", _format_user_error(exc, provider=provider, api_key=api_key), "", "")
        return

    preset = GRADIO_PROVIDER_PRESETS.get(provider, {})
    chosen_model = (model or "").strip() or str(preset.get("default_model") or DEFAULT_HF_LOCAL_MODEL)
    chosen_critic = (critic_model or "").strip() or str(
        preset.get("default_critic") or chosen_model
    )

    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    ordered_steps: list[dict[str, Any]] = []
    step_index: dict[str, int] = {}
    outcome: dict[str, VerifiedResponse | Exception | None] = {"result": None, "error": None}

    async def _on_event(payload: dict[str, Any]) -> None:
        await queue.put(payload)

    async def _worker() -> None:
        try:
            if mode == "baseline":
                await _on_event(
                    {
                        "node": "round1",
                        "label": "Baseline",
                        "status": "running",
                        "ms": None,
                        "detail": "Running single-agent baseline",
                    }
                )
                t0 = time.perf_counter()
                agent = SingleAgentBaseline(factory(chosen_model))
                res = await agent.run(cleaned_prompt)
                await _on_event(
                    {
                        "node": "round1",
                        "label": "Baseline",
                        "status": "done",
                        "ms": round((time.perf_counter() - t0) * 1000.0, 1),
                        "detail": f"{res.confidence.value} ({res.confidence_score:.2f})",
                    }
                )
                outcome["result"] = res
            else:
                ver_mode = (
                    _select_auto_mode(cleaned_prompt)
                    if mode == "auto"
                    else VerificationMode(mode)
                )
                consensus = _build_consensus_runner(
                    factory=factory,
                    mode=ver_mode,
                    model=chosen_model,
                    critic_model=chosen_critic,
                    sandbox_timeout=sandbox_timeout,
                    calibrator=calibrator,
                )
                maybe = consensus.run(cleaned_prompt, on_event=_on_event)
                outcome["result"] = await maybe if inspect.isawaitable(maybe) else maybe
        except Exception as exc:  # noqa: BLE001
            outcome["error"] = exc
        finally:
            await queue.put(None)

    task = asyncio.create_task(_worker())
    try:
        while True:
            event = await queue.get()
            if event is None:
                break
            node = str(event.get("node") or len(ordered_steps))
            if node in step_index:
                ordered_steps[step_index[node]] = event
            else:
                step_index[node] = len(ordered_steps)
                ordered_steps.append(event)
            yield (
                render_steps(ordered_steps),
                "⏳ *Đang xử lý kiểm chứng...*",
                "",
                "",
            )
    finally:
        if not task.done():
            task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    steps_out = render_steps(ordered_steps)
    err = outcome["error"]
    if err is not None:
        yield (
            steps_out,
            _format_user_error(err, provider=provider, api_key=api_key),
            "",
            "",
        )
        return

    res = outcome["result"]
    if res is None:
        yield (steps_out, "❌ **Không nhận được kết quả từ hệ thống.**", "", "")
        return

    answer_md, code_str, evidence_md = format_verified_response(res)
    yield (steps_out, answer_md, code_str, evidence_md)


async def run_compare_pair(
    *,
    prompt: str,
    verification_mode: Literal["fast", "standard", "deep"] = "standard",
    provider: GradioProviderName = "hf_local",
    model: str = DEFAULT_HF_LOCAL_MODEL,
    critic_model: str | None = None,
    api_key: str = "",
    api_base_url: str | None = None,
    sandbox_timeout: float = 8.0,
    calibrator: LearnedCalibrator | None = None,
    hf_loader: HFLoader | None = None,
    cloud_client_factory: CloudClientFactory | None = None,
) -> tuple[str, str, str]:
    """Run Baseline and Multi-Agent Consensus side-by-side and format comparison markdown."""
    cleaned_prompt = prompt.strip()
    if not cleaned_prompt:
        msg = "⚠️ **Vui lòng nhập prompt để so sánh.**"
        return msg, "", ""
    if len(cleaned_prompt) > _MAX_PROMPT_CHARS:
        msg = f"⚠️ **Prompt vượt quá giới hạn {_MAX_PROMPT_CHARS} ký tự.**"
        return msg, "", ""

    try:
        factory = build_gradio_client_factory(
            provider,
            api_key=api_key,
            api_base_url=api_base_url,
            hf_loader=hf_loader,
            cloud_client_factory=cloud_client_factory,
        )
        preset = GRADIO_PROVIDER_PRESETS.get(provider, {})
        chosen_model = (model or "").strip() or str(
            preset.get("default_model") or DEFAULT_HF_LOCAL_MODEL
        )
        chosen_critic = (critic_model or "").strip() or str(
            preset.get("default_critic") or chosen_model
        )

        baseline_agent = SingleAgentBaseline(factory(chosen_model))
        consensus_agent = _build_consensus_runner(
            factory=factory,
            mode=VerificationMode(verification_mode),
            model=chosen_model,
            critic_model=chosen_critic,
            sandbox_timeout=sandbox_timeout,
            calibrator=calibrator,
        )
        baseline_resp = await baseline_agent.run(cleaned_prompt)
        verified_resp = await consensus_agent.run(cleaned_prompt)
    except Exception as exc:  # noqa: BLE001
        err_msg = _format_user_error(exc, provider=provider, api_key=api_key)
        return err_msg, err_msg, err_msg

    base_ans, base_code, base_ev = format_verified_response(baseline_resp)
    ver_ans, ver_code, ver_ev = format_verified_response(verified_resp)

    baseline_md = base_ans
    if base_code:
        baseline_md += f"\n\n```python\n{base_code}\n```"
    baseline_md += f"\n\n{base_ev}"

    verified_md = ver_ans
    if ver_code:
        verified_md += f"\n\n```python\n{ver_code}\n```"
    verified_md += f"\n\n{ver_ev}"

    base_sb = (
        "PASS"
        if baseline_resp.execution_result and baseline_resp.execution_result.passed
        else "FAIL/NONE"
    )
    ver_sb = (
        "PASS"
        if verified_resp.execution_result and verified_resp.execution_result.passed
        else "FAIL/NONE"
    )
    summary_md = (
        "### Bảng đối chiếu nhanh\n"
        "| Tiêu chí | Single-Agent Baseline | Verified Consensus |\n"
        "| :--- | :---: | :---: |\n"
        f"| **Độ tin cậy** | `{baseline_resp.confidence.value}` ({baseline_resp.confidence_score:.2f}) "
        f"| **`{verified_resp.confidence.value}` ({verified_resp.confidence_score:.2f})** |\n"
        f"| **Sandbox Python** | `{base_sb}` | **`{ver_sb}`** |\n"
        f"| **Độ trễ** | `{(baseline_resp.total_latency_ms or 0.0) / 1000.0:.2f}s` "
        f"| `{(verified_resp.total_latency_ms or 0.0) / 1000.0:.2f}s` |"
    )
    return baseline_md, verified_md, summary_md
