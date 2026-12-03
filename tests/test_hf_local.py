"""Offline unit tests for HuggingFaceLocalClient without downloading real weights."""

import asyncio
from typing import Any

from verified_ai.llm import HuggingFaceLocalClient, Message


class _FakeEncoded(dict[str, Any]):
    def to(self, _device: object) -> "_FakeEncoded":
        return self


class _FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def __init__(self, *, has_template: bool = True) -> None:
        self.calls: list[str] = []
        self.decode_inputs: list[list[int]] = []
        if not has_template:
            self.apply_chat_template = None  # type: ignore[assignment]

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        del tokenize, add_generation_prompt
        return "<chat>" + "|".join(f"{m['role']}:{m['content']}" for m in messages) + "|assistant:"

    def __call__(self, prompt: str, *, return_tensors: str = "pt") -> _FakeEncoded:
        del return_tensors
        self.calls.append(prompt)
        return _FakeEncoded({"input_ids": [[10, 11, 12]]})

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        self.decode_inputs.append(list(token_ids))
        return "decoded-response"


class _FakeModel:
    device = "cpu"

    def __init__(self) -> None:
        self.generate_kwargs: list[dict[str, Any]] = []

    def generate(self, **kwargs: Any) -> list[list[int]]:
        self.generate_kwargs.append(kwargs)
        prompt_ids = kwargs["input_ids"][0]
        return [list(prompt_ids) + [99, 100, 101, 102]]


def test_hf_local_client_greedy_json_and_caching() -> None:
    """Client should cache loaded model, format templates, and disable sampling at temp=0."""
    fake_tok = _FakeTokenizer(has_template=True)
    fake_model = _FakeModel()
    load_count = 0

    def _loader(_model_id: str) -> tuple[Any, Any]:
        nonlocal load_count
        load_count += 1
        return fake_tok, fake_model

    client = HuggingFaceLocalClient(
        model="Qwen/Qwen2.5-Coder-0.5B-Instruct",
        default_max_new_tokens=128,
        max_new_tokens_cap=256,
        model_loader=_loader,
    )
    assert "Qwen/Qwen2.5-Coder-0.5B-Instruct" in repr(client)

    async def _run() -> None:
        resp1 = await client.generate(
            [Message(role="user", content="Write add")],
            temperature=0.0,
            json_mode=True,
            max_tokens=999,
        )
        resp2 = await client.generate(
            [Message(role="user", content="Second prompt")],
            temperature=0.4,
            json_mode=False,
            max_tokens=64,
        )

        assert resp1.content == "decoded-response"
        assert resp1.usage.prompt_tokens == 3
        assert resp1.usage.completion_tokens == 4
        assert resp1.usage.estimated_cost_usd == 0.0
        assert resp2.content == "decoded-response"

    asyncio.run(_run())

    assert load_count == 1
    assert "valid JSON object" in fake_tok.calls[0]
    assert fake_model.generate_kwargs[0]["do_sample"] is False
    assert "temperature" not in fake_model.generate_kwargs[0]
    assert fake_model.generate_kwargs[0]["max_new_tokens"] == 256

    assert fake_model.generate_kwargs[1]["do_sample"] is True
    assert fake_model.generate_kwargs[1]["temperature"] == 0.4
    assert fake_model.generate_kwargs[1]["max_new_tokens"] == 64


def test_hf_local_client_fallback_chat_formatting() -> None:
    """When tokenizer has no apply_chat_template, fallback should still format messages."""
    fake_tok = _FakeTokenizer(has_template=False)
    fake_model = _FakeModel()
    client = HuggingFaceLocalClient(
        model="custom/tiny",
        model_loader=lambda _m: (fake_tok, fake_model),
    )

    resp = asyncio.run(
        client.generate(
            [
                Message(role="system", content="Be brief"),
                Message(role="user", content="Hi"),
            ]
        )
    )
    assert resp.content == "decoded-response"
    assert fake_tok.calls[0].startswith("system: Be brief\nuser: Hi\nassistant: ")
