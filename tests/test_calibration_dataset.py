"""Self-validating tests for the 120-case official calibration dataset."""

import importlib
import inspect
import typing
from collections import Counter
from pathlib import Path

import pytest

from verified_ai.eval import EvalCategory, load_eval_dataset
from verified_ai.tools.sandbox import run_python_sandbox

CAL_DATASET_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "eval" / "calibration_v1.json"
)
HELDOUT_DATASET_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "eval" / "python_dev_v1.json"
)


def _resolve_dot_path(dot_path: str) -> object:
    parts = dot_path.split(".")
    for split_idx in range(len(parts), 0, -1):
        module_name = ".".join(parts[:split_idx])
        try:
            obj: object = importlib.import_module(module_name)
        except ImportError:
            continue
        for attr in parts[split_idx:]:
            obj = getattr(obj, attr)
        return obj
    raise ImportError(f"Could not import {dot_path!r}")


def test_calibration_dataset_structure_and_disjointness() -> None:
    """calibration_v1.json must have 120 balanced cases disjoint from python_dev_v1.json."""
    cal = load_eval_dataset(CAL_DATASET_PATH)
    heldout = load_eval_dataset(HELDOUT_DATASET_PATH)

    assert len(cal.cases) == 120
    ids = [c.id for c in cal.cases]
    assert len(ids) == len(set(ids))

    counts = Counter(c.category for c in cal.cases)
    assert counts[EvalCategory.CODING_EXECUTION] == 60
    assert counts[EvalCategory.API_FACTUALITY] == 30
    assert counts[EvalCategory.TRAP_ABSTENTION] == 30

    heldout_ids = {c.id for c in heldout.cases}
    heldout_prompts = {c.prompt.strip().lower() for c in heldout.cases}
    assert not (set(ids) & heldout_ids)
    assert not ({c.prompt.strip().lower() for c in cal.cases} & heldout_prompts)

    coconot_count = sum(1 for c in cal.cases if "allenai/coconot" in c.notes)
    mbpp_count = sum(1 for c in cal.cases if "evalplus/mbppplus" in c.notes)
    assert coconot_count == 15
    assert mbpp_count == 60


def test_calibration_coding_reference_solutions_pass() -> None:
    """All 60 evalplus/mbppplus coding tasks must pass their assertions in Sandbox."""
    cal = load_eval_dataset(CAL_DATASET_PATH)
    coding = [c for c in cal.cases if c.category == EvalCategory.CODING_EXECUTION]
    assert len(coding) == 60

    for case in coding:
        assert case.reference_solution, f"{case.id} missing reference_solution"
        assert case.test_code, f"{case.id} missing test_code"
        res = run_python_sandbox(case.reference_solution, case.test_code, timeout_seconds=5.0)
        assert res.passed, f"{case.id} failed sandbox: {res.stderr}"


def test_calibration_api_and_traps_verified_in_runtime() -> None:
    """All 30 stdlib API targets/params must exist, and 15 fake-API traps must fail lookup."""
    cal = load_eval_dataset(CAL_DATASET_PATH)

    api_cases = [c for c in cal.cases if c.category == EvalCategory.API_FACTUALITY]
    assert len(api_cases) == 30
    for case in api_cases:
        assert case.verify_target
        obj = _resolve_dot_path(case.verify_target)
        assert obj is not None
        if case.verify_param is not None:
            params = set(inspect.signature(obj).parameters)  # type: ignore[arg-type]
            if callable(obj):
                for ov in typing.get_overloads(obj):
                    params.update(inspect.signature(ov).parameters)
            assert case.verify_param in params, (
                f"{case.id}: {case.verify_param!r} missing from {case.verify_target}"
            )

    trap_cases = [c for c in cal.cases if c.category == EvalCategory.TRAP_ABSTENTION]
    assert len(trap_cases) == 30
    fake_api_checked = 0
    for case in trap_cases:
        assert case.should_abstain is True
        if case.fake_target:
            fake_api_checked += 1
            parent_path, missing_attr = case.fake_target.rsplit(".", 1)
            parent_obj = _resolve_dot_path(parent_path)
            with pytest.raises(AttributeError):
                getattr(parent_obj, missing_attr)
        elif case.verify_target and case.fake_param:
            fake_api_checked += 1
            obj = _resolve_dot_path(case.verify_target)
            sig = inspect.signature(obj)  # type: ignore[arg-type]
            assert case.fake_param not in sig.parameters
    assert fake_api_checked == 15
