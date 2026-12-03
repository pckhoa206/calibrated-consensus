"""In-process Hugging Face Transformers client with ZeroGPU (`@spaces.GPU`) support."""

import asyncio
import logging
import os
import sys
import threading
import time
from collections.abc import Callable
from contextlib import nullcontext
from typing import Any

from verified_ai.llm.base import LLMResponse, Message
from verified_ai.schemas import UsageMetrics

logger = logging.getLogger(__name__)

DEFAULT_HF_LOCAL_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

_MODEL_CACHE: dict[tuple[str, int | None], tuple[Any, Any]] = {}
_MODEL_LOCK = threading.Lock()
_GENERATE_LOCK = threading.Lock()

try:
    import spaces as _hf_spaces

    _GPU_DECORATOR: Callable[[Callable[..., Any]], Callable[..., Any]] = _hf_spaces.GPU(duration=60)
except Exception:  # noqa: BLE001

    def _GPU_DECORATOR(fn: Callable[..., Any]) -> Callable[..., Any]:
        return fn


def _ensure_hf_cache_env() -> None:
    """Point HF_HOME to writable /tmp/hf_cache when running inside HF Spaces."""
    if os.getenv("SPACE_ID") and not os.getenv("HF_HOME"):
        os.environ["HF_HOME"] = "/tmp/hf_cache"


def _default_load_model(model_id: str) -> tuple[Any, Any]:
    """Lazily import torch/transformers and load tokenizer + model onto CUDA or CPU."""
    _ensure_hf_cache_env()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    dtype = torch.bfloat16 if hasattr(torch, "bfloat16") else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("Retrying model load without torch_dtype/low_cpu_mem_usage: %s", exc)
        model = AutoModelForCausalLM.from_pretrained(model_id)
    if hasattr(model, "to"):
        model = model.to(device)
    if hasattr(model, "eval"):
        model.eval()
    return tokenizer, model


def _format_chat_prompt(
    tokenizer: Any,
    msg_dicts: list[dict[str, str]],
    *,
    json_mode: bool,
) -> str:
    if json_mode:
        combined = "\n".join(m["content"] for m in msg_dicts).lower()
        if "json" not in combined:
            msg_dicts = [
                *msg_dicts,
                {
                    "role": "system",
                    "content": "Respond ONLY with a valid JSON object matching the schema.",
                },
            ]

    apply_template = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_template):
        try:
            rendered = apply_template(
                msg_dicts,
                tokenize=False,
                add_generation_prompt=True,
            )
            if isinstance(rendered, str) and rendered:
                return rendered
        except Exception as exc:  # noqa: BLE001
            logger.debug("Chat template unavailable, falling back to plain prompt: %s", exc)

    lines = [f"{m['role']}: {m['content']}" for m in msg_dicts]
    lines.append("assistant: ")
    return "\n".join(lines)


def _run_tokenizer_and_model(
    tokenizer: Any,
    model: Any,
    msg_dicts: list[dict[str, str]],
    *,
    json_mode: bool,
    max_new_tokens: int,
    temperature: float,
) -> tuple[str, int, int]:
    prompt_text = _format_chat_prompt(tokenizer, msg_dicts, json_mode=json_mode)

    gen_kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens}
    if temperature > 0.0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = float(temperature)
    else:
        gen_kwargs["do_sample"] = False

    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", None)
    if pad_id is not None:
        gen_kwargs["pad_token_id"] = pad_id

    torch_mod = sys.modules.get("torch")
    inference_ctx = (
        torch_mod.inference_mode()
        if torch_mod is not None and hasattr(torch_mod, "inference_mode")
        else nullcontext()
    )

    with inference_ctx:
        encoded = tokenizer(prompt_text, return_tensors="pt")
        input_ids = encoded["input_ids"]
        input_len = (
            int(input_ids.shape[-1])
            if hasattr(input_ids, "shape")
            else len(input_ids[0])
        )
        model_device = getattr(model, "device", None)
        if model_device is not None and hasattr(encoded, "to"):
            encoded = encoded.to(model_device)
        output_ids = model.generate(**encoded, **gen_kwargs)

    generated = output_ids[0][input_len:]
    completion_tokens = len(generated)
    content = tokenizer.decode(generated, skip_special_tokens=True)
    return str(content), input_len, completion_tokens


@_GPU_DECORATOR
def _generate_messages_on_device(
    model_id: str,
    msg_dicts: list[dict[str, str]],
    json_mode: bool,
    max_new_tokens: int,
    temperature: float,
) -> tuple[str, int, int]:
    """Top-level picklable entrypoint decorated with `@spaces.GPU(duration=60)` on ZeroGPU."""
    cache_key = (model_id, None)
    with _MODEL_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is None:
            cached = _default_load_model(model_id)
            _MODEL_CACHE[cache_key] = cached
        tokenizer, model = cached

    return _run_tokenizer_and_model(
        tokenizer,
        model,
        msg_dicts,
        json_mode=json_mode,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )


class HuggingFaceLocalClient:
    """Async wrapper around local Hugging Face `transformers` generation satisfying `LLMClient`."""

    def __init__(
        self,
        model: str = DEFAULT_HF_LOCAL_MODEL,
        *,
        default_max_new_tokens: int = 384,
        max_new_tokens_cap: int = 512,
        model_loader: Callable[[str], tuple[Any, Any]] | None = None,
    ) -> None:
        self.model = model
        self.default_max_new_tokens = max(16, default_max_new_tokens)
        self.max_new_tokens_cap = max(self.default_max_new_tokens, max_new_tokens_cap)
        self._model_loader = model_loader

    def __repr__(self) -> str:
        return f"HuggingFaceLocalClient(model={self.model!r})"

    def _get_custom_tokenizer_and_model(self) -> tuple[Any, Any]:
        assert self._model_loader is not None
        cache_key = (self.model, id(self._model_loader))
        with _MODEL_LOCK:
            cached = _MODEL_CACHE.get(cache_key)
            if cached is None:
                cached = self._model_loader(self.model)
                _MODEL_CACHE[cache_key] = cached
            return cached

    def _generate_sync(
        self,
        messages: list[Message],
        *,
        temperature: float,
        json_mode: bool,
        max_tokens: int | None,
    ) -> tuple[str, int, int]:
        msg_dicts = [{"role": m.role, "content": m.content} for m in messages]
        requested = max_tokens if max_tokens is not None else self.default_max_new_tokens
        target_max_tokens = max(16, min(int(requested), self.max_new_tokens_cap))

        with _GENERATE_LOCK:
            if self._model_loader is None:
                return _generate_messages_on_device(
                    self.model,
                    msg_dicts,
                    json_mode,
                    target_max_tokens,
                    temperature,
                )
            tokenizer, model = self._get_custom_tokenizer_and_model()
            return _run_tokenizer_and_model(
                tokenizer,
                model,
                msg_dicts,
                json_mode=json_mode,
                max_new_tokens=target_max_tokens,
                temperature=temperature,
            )

    async def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        json_mode: bool = False,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Run local/ZeroGPU generation in a worker thread without blocking the event loop."""
        start = time.perf_counter()
        content, prompt_tokens, completion_tokens = await asyncio.to_thread(
            self._generate_sync,
            messages,
            temperature=temperature,
            json_mode=json_mode,
            max_tokens=max_tokens,
        )
        latency_ms = (time.perf_counter() - start) * 1000.0
        usage = UsageMetrics(
            model=self.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            estimated_cost_usd=0.0,
        )
        return LLMResponse(content=content, usage=usage, finish_reason="stop")
