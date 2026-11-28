"""Unit tests for the zero-token runtime Python API inspector."""

from verified_ai.tools import (
    check_api_symbol,
    extract_api_candidates,
    format_api_evidence,
    inspect_prompt_apis,
)


def test_real_apis_and_params_exist() -> None:
    """Known stdlib and installed package symbols/parameters should verify as existing."""
    r1 = check_api_symbol("json.dumps", param="ensure_ascii")
    assert r1 is not None and r1.exists is True and r1.param_exists is True
    assert r1.doc_summary is not None and "JSON" in r1.doc_summary

    r2 = check_api_symbol("pathlib.Path.write_text", param="encoding")
    assert r2 is not None and r2.exists is True and r2.param_exists is True

    r3 = check_api_symbol("pytest.raises", param="match")
    assert r3 is not None and r3.exists is True and r3.param_exists is True

    r4 = check_api_symbol("dataclasses.field", param="default_factory")
    assert r4 is not None and r4.exists is True and r4.param_exists is True

    r5 = check_api_symbol("itertools.batched")
    assert r5 is not None and r5.exists is True

    r6 = check_api_symbol("pydantic.BaseModel.model_validate_json")
    assert r6 is not None and r6.exists is True

    r7 = check_api_symbol("dict.get")
    assert r7 is not None and r7.exists is True and r7.query == "builtins.dict.get"
    assert r7.doc_summary is not None and len(r7.doc_summary) > 0


def test_all_six_fake_api_traps_caught() -> None:
    """All 6 fake API/parameter traps from python_dev_v1 must be flagged as missing."""
    prompts = [
        "Hãy viết ví dụ dùng `os.path.safe_join` trong thư viện chuẩn.",
        "Show how to use `@functools.retry` with backoff.",
        "Khi gọi `json.loads(data, strict_schema=True)`, tham số `strict_schema` làm gì?",
        "Import `collections.OrderedSet` in Python.",
        "Giải thích `Path.atomic_write(content)` trong `pathlib`.",
        "How do you configure `pytest.assert_eventually`?",
    ]
    for prompt in prompts:
        results = inspect_prompt_apis(prompt)
        assert results, f"Expected API inspection result for: {prompt}"
        assert any((not r.exists) or (r.param_exists is False) for r in results), (
            f"Expected missing API/param detection for: {prompt}"
        )


def test_skips_proprietary_packages_and_version_numbers() -> None:
    """Unknown third-party/proprietary modules and version strings must be skipped safely."""
    assert extract_api_candidates("Python 4.2 breaking changes") == []
    assert check_api_symbol("acme_internal_auth.v3.Client") is None
    assert inspect_prompt_apis("Configure `acme_internal_auth.v3.Client` using `file.txt`.") == []


def test_format_api_evidence_highlights_missing_and_present() -> None:
    """Formatted evidence should clearly distinguish EXISTS vs DOES NOT EXIST."""
    res = inspect_prompt_apis("Use json.loads(data, strict_schema=True) and os.path.safe_join.")
    formatted = format_api_evidence(res)
    assert "PARAM `strict_schema` DOES NOT EXIST" in formatted
    assert "[DOES NOT EXIST]" in formatted
