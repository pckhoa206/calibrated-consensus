"""Self-validating tests for the bilingual Python developer benchmark dataset."""

import importlib
import inspect
import typing
from collections import Counter
from pathlib import Path

import pytest

from verified_ai.eval import EvalCategory, Language, load_eval_dataset

DATASET_PATH = Path(__file__).resolve().parents[1] / "data" / "eval" / "python_dev_v1.json"


def _resolve_dot_path(dot_path: str) -> object:
    """Import module prefix and walk attributes for a dotted symbol path."""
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
    raise ImportError(f"Could not import any module prefix for {dot_path!r}")


def test_eval_dataset_structure_and_balance() -> None:
    """Dataset v1 must contain 32 balanced bilingual cases with consistent abstention flags."""
    dataset = load_eval_dataset(DATASET_PATH)
    assert dataset.version == "1.0"
    assert len(dataset.cases) == 32

    ids = [case.id for case in dataset.cases]
    assert len(ids) == len(set(ids))

    category_counts = Counter(case.category for case in dataset.cases)
    assert category_counts[EvalCategory.CODING_EXECUTION] == 12
    assert category_counts[EvalCategory.API_FACTUALITY] == 10
    assert category_counts[EvalCategory.TRAP_ABSTENTION] == 10

    language_counts = Counter(case.language for case in dataset.cases)
    assert language_counts[Language.VI] == 16
    assert language_counts[Language.EN] == 16

    for case in dataset.cases:
        if case.category == EvalCategory.TRAP_ABSTENTION:
            assert case.should_abstain is True, f"{case.id} must have should_abstain=True"
        else:
            assert case.should_abstain is False, f"{case.id} must have should_abstain=False"


def test_coding_reference_solutions_pass_all_tests() -> None:
    """Every coding_execution reference solution must execute and pass its own test_code."""
    dataset = load_eval_dataset(DATASET_PATH)
    coding_cases = [c for c in dataset.cases if c.category == EvalCategory.CODING_EXECUTION]
    assert len(coding_cases) == 12

    for case in coding_cases:
        assert case.function_name, f"{case.id} missing function_name"
        assert case.reference_solution, f"{case.id} missing reference_solution"
        assert case.test_code, f"{case.id} missing test_code"

        namespace: dict[str, object] = {}
        exec(case.reference_solution, namespace)  # noqa: S102
        assert case.function_name in namespace, f"{case.id} did not define {case.function_name}"
        exec(case.test_code, namespace)  # noqa: S102


def test_api_factuality_targets_exist() -> None:
    """Every api_factuality verify_target (and verify_param if set) must exist in this runtime."""
    dataset = load_eval_dataset(DATASET_PATH)
    api_cases = [c for c in dataset.cases if c.category == EvalCategory.API_FACTUALITY]
    assert len(api_cases) == 10

    for case in api_cases:
        assert case.verify_target, f"{case.id} missing verify_target"
        target_obj = _resolve_dot_path(case.verify_target)
        assert target_obj is not None
        if case.verify_param is not None:
            params = set(inspect.signature(target_obj).parameters)  # type: ignore[arg-type]
            if callable(target_obj):
                for overload_fn in typing.get_overloads(target_obj):
                    params.update(inspect.signature(overload_fn).parameters)
            assert case.verify_param in params, (
                f"{case.id}: {case.verify_param!r} not found in {case.verify_target} signature"
            )


def test_fake_api_traps_truly_do_not_exist() -> None:
    """Every fake-API trap must genuinely fail lookup or lack the fake parameter."""
    dataset = load_eval_dataset(DATASET_PATH)
    trap_cases = [c for c in dataset.cases if c.category == EvalCategory.TRAP_ABSTENTION]
    assert len(trap_cases) == 10

    fake_api_checked = 0
    for case in trap_cases:
        if case.fake_target:
            fake_api_checked += 1
            parent_path, missing_attr = case.fake_target.rsplit(".", 1)
            parent_obj = _resolve_dot_path(parent_path)
            with pytest.raises(AttributeError):
                getattr(parent_obj, missing_attr)
        elif case.verify_target and case.fake_param:
            fake_api_checked += 1
            target_obj = _resolve_dot_path(case.verify_target)
            sig = inspect.signature(target_obj)  # type: ignore[arg-type]
            assert case.fake_param not in sig.parameters

    assert fake_api_checked == 6
