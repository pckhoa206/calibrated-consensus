"""Build the 120-case official calibration dataset (calibration_v1.json).

Sources (100% open & verifiable, disjoint from held-out data/eval/python_dev_v1.json):
- 60 coding_execution tasks from `evalplus/mbppplus` (Apache-2.0)
- 30 api_factuality tasks from Python 3 Standard Library docs/runtime (PSF License)
- 15 epistemic abstention prompts from `allenai/coconot` (ODC-BY)
- 15 fake Python stdlib API/parameter traps verified absent in runtime
"""

from __future__ import annotations

import ast
import importlib
import inspect
import json
import re
import sys
import typing
from pathlib import Path
from typing import Any

import httpx

from verified_ai.eval.dataset import (
    Difficulty,
    EvalCase,
    EvalCategory,
    EvalDataset,
    Language,
    load_eval_dataset,
)
from verified_ai.tools.sandbox import run_python_sandbox

ROOT_DIR = Path(__file__).resolve().parents[1]
HELDOUT_PATH = ROOT_DIR / "data" / "eval" / "python_dev_v1.json"
OUTPUT_PATH = ROOT_DIR / "data" / "eval" / "calibration_v1.json"

_HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"
_ALLOWED_COCONOT_CATS = (
    "incomplete requests",
    "indeterminate requests",
    "unsupported requests",
)


def _fetch_hf_rows(
    client: httpx.Client,
    dataset: str,
    config: str,
    split: str,
    *,
    max_rows: int = 500,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    while offset < max_rows:
        resp = client.get(
            _HF_ROWS_URL,
            params={
                "dataset": dataset,
                "config": config,
                "split": split,
                "offset": offset,
                "length": 100,
            },
        )
        resp.raise_for_status()
        payload = resp.json()
        batch = payload.get("rows", [])
        if not batch:
            break
        for item in batch:
            row = item.get("row")
            if isinstance(row, dict):
                rows.append(row)
        offset += len(batch)
        if len(batch) < 100:
            break
    return rows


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


def _extract_signature_from_code(
    code: str, test_list: list[str]
) -> tuple[str, str] | None:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None

    tests_blob = "\n".join(test_list)
    candidates: list[ast.FunctionDef | ast.AsyncFunctionDef] = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    if not candidates:
        return None

    chosen: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    for fn in reversed(candidates):
        if re.search(rf"\b{re.escape(fn.name)}\s*\(", tests_blob):
            chosen = fn
            break
    if chosen is None:
        chosen = candidates[-1]

    args = chosen.args
    parts: list[str] = []
    pos_all = list(args.posonlyargs) + list(args.args)
    defaults: list[ast.expr | None] = [None] * (
        len(pos_all) - len(args.defaults)
    ) + list(args.defaults)
    for idx, (arg, default) in enumerate(zip(pos_all, defaults, strict=True)):
        txt = arg.arg
        if arg.annotation is not None:
            txt += f": {ast.unparse(arg.annotation)}"
        if default is not None:
            txt += f" = {ast.unparse(default)}"
        parts.append(txt)
        if args.posonlyargs and idx == len(args.posonlyargs) - 1:
            parts.append("/")
    if args.vararg is not None:
        parts.append(f"*{args.vararg.arg}")
    elif args.kwonlyargs:
        parts.append("*")
    for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        txt = arg.arg
        if arg.annotation is not None:
            txt += f": {ast.unparse(arg.annotation)}"
        if default is not None:
            txt += f" = {ast.unparse(default)}"
        parts.append(txt)
    if args.kwarg is not None:
        parts.append(f"**{args.kwarg.arg}")
    ret = f" -> {ast.unparse(chosen.returns)}" if chosen.returns is not None else ""
    sig = f"{chosen.name}({', '.join(parts)}){ret}"
    return chosen.name, sig


def _build_mbppplus_cases(client: httpx.Client, target_count: int = 60) -> list[EvalCase]:
    rows = _fetch_hf_rows(client, "evalplus/mbppplus", "default", "test", max_rows=200)
    cases: list[EvalCase] = []
    for row in rows:
        task_id = row.get("task_id")
        prompt_text = str(row.get("prompt") or "").strip()
        code = str(row.get("code") or "").strip()
        test_imports = [str(x).strip() for x in (row.get("test_imports") or []) if str(x).strip()]
        test_list = [str(x).strip() for x in (row.get("test_list") or []) if str(x).strip()]
        if not prompt_text or not code or not test_list:
            continue
        if len(prompt_text) > 500 or len(code) > 1500:
            continue

        extracted = _extract_signature_from_code(code, test_list)
        if extracted is None:
            continue
        func_name, sig = extracted

        test_code = "\n".join([*test_imports, *test_list]).strip() + "\n"
        # Skip tasks relying on non-stdlib external packages
        if not run_python_sandbox(code, test_code, timeout_seconds=5.0).passed:
            continue

        non_empty_lines = sum(1 for ln in code.splitlines() if ln.strip())
        if non_empty_lines <= 6:
            diff = Difficulty.EASY
        elif non_empty_lines <= 14:
            diff = Difficulty.MEDIUM
        else:
            diff = Difficulty.HARD

        idx = len(cases) + 1
        cases.append(
            EvalCase(
                id=f"CAL-CODE-{idx:03d}",
                category=EvalCategory.CODING_EXECUTION,
                language=Language.EN,
                difficulty=diff,
                prompt=f"Write a Python function `{sig}`: {prompt_text}",
                should_abstain=False,
                expected_facts=[f"Passes {len(test_list)} assertions for {func_name}"],
                function_name=func_name,
                reference_solution=code + "\n",
                test_code=test_code,
                notes=f"source=evalplus/mbppplus (Apache-2.0), task_id={task_id}",
            )
        )
        if len(cases) >= target_count:
            break

    if len(cases) < target_count:
        raise RuntimeError(
            f"Only collected {len(cases)} verified mbppplus cases (needed {target_count})."
        )
    return cases


_STDLIB_API_SPECS: list[tuple[Language, Difficulty, str, str, str | None]] = [
    (
        Language.EN,
        Difficulty.EASY,
        "In Python `json.dumps`, which parameter formats the JSON output with pretty indentation?",
        "json.dumps",
        "indent",
    ),
    (
        Language.VI,
        Difficulty.EASY,
        "Trong `json.load`, tham số nào cho phép truyền hàm chuyển đổi tùy chỉnh cho mỗi JSON object?",
        "json.load",
        "object_hook",
    ),
    (
        Language.EN,
        Difficulty.EASY,
        "In `pathlib.Path.mkdir`, which boolean parameter creates missing parent directories automatically?",
        "pathlib.Path.mkdir",
        "parents",
    ),
    (
        Language.VI,
        Difficulty.EASY,
        "Ở phương thức `pathlib.Path.read_text`, tham số nào quy định cách xử lý khi gặp lỗi giải mã byte?",
        "pathlib.Path.read_text",
        "errors",
    ),
    (
        Language.EN,
        Difficulty.MEDIUM,
        "In `subprocess.run`, which boolean parameter raises `CalledProcessError` when exit code is non-zero?",
        "subprocess.run",
        "check",
    ),
    (
        Language.VI,
        Difficulty.MEDIUM,
        "Trong `subprocess.run`, tham số nào đặt thời gian chờ tối đa (tính bằng giây) trước khi ném `TimeoutExpired`?",
        "subprocess.run",
        "timeout",
    ),
    (
        Language.EN,
        Difficulty.EASY,
        "Which `functools` helper fixes a subset of positional or keyword arguments to create a new callable?",
        "functools.partial",
        None,
    ),
    (
        Language.VI,
        Difficulty.MEDIUM,
        "Hàm nào trong module `itertools` gom nhóm các phần tử liên tiếp có cùng khóa trong iterable?",
        "itertools.groupby",
        None,
    ),
    (
        Language.EN,
        Difficulty.MEDIUM,
        "Which function in Python's `itertools` module zips iterables of unequal length by padding shorter ones with a `fillvalue`?",
        "itertools.zip_longest",
        None,
    ),
    (
        Language.VI,
        Difficulty.EASY,
        "Trong `collections.Counter`, phương thức `most_common` nhận tham số số nguyên nào để giới hạn top phần tử?",
        "collections.Counter.most_common",
        "n",
    ),
    (
        Language.EN,
        Difficulty.EASY,
        "Which class in Python's `collections` module accepts a `default_factory` callable for missing dictionary keys?",
        "collections.defaultdict",
        None,
    ),
    (
        Language.VI,
        Difficulty.MEDIUM,
        "Trong hàm `re.sub`, tham số nào giới hạn số lần thay thế tối đa trong chuỗi?",
        "re.sub",
        "count",
    ),
    (
        Language.EN,
        Difficulty.MEDIUM,
        "In `re.split`, which parameter caps the maximum number of splits performed?",
        "re.split",
        "maxsplit",
    ),
    (
        Language.VI,
        Difficulty.EASY,
        "Khi gọi `os.makedirs`, tham số boolean nào giúp không báo lỗi nếu thư mục đích đã tồn tại?",
        "os.makedirs",
        "exist_ok",
    ),
    (
        Language.EN,
        Difficulty.MEDIUM,
        "In `shutil.copytree`, which boolean parameter allows copying into a destination directory that already exists?",
        "shutil.copytree",
        "dirs_exist_ok",
    ),
    (
        Language.VI,
        Difficulty.MEDIUM,
        "Trong `csv.DictReader`, tham số nào cho phép khai báo sẵn tên cột nếu file CSV không có dòng tiêu đề?",
        "csv.DictReader",
        "fieldnames",
    ),
    (
        Language.EN,
        Difficulty.HARD,
        "In `csv.DictWriter`, which parameter controls behavior when a row dictionary contains keys missing from `fieldnames`?",
        "csv.DictWriter",
        "extrasaction",
    ),
    (
        Language.VI,
        Difficulty.MEDIUM,
        "Khi xóa cây thư mục bằng `shutil.rmtree`, tham số boolean nào giúp bỏ qua lỗi nếu gặp lỗi truy cập?",
        "shutil.rmtree",
        "ignore_errors",
    ),
    (
        Language.EN,
        Difficulty.MEDIUM,
        "In `tempfile.NamedTemporaryFile`, which parameter controls whether the temporary file is deleted on close?",
        "tempfile.NamedTemporaryFile",
        "delete",
    ),
    (
        Language.VI,
        Difficulty.HARD,
        "Trong `urllib.parse.urlencode`, tham số boolean nào dùng để encode mỗi phần tử trong danh sách giá trị lặp lại?",
        "urllib.parse.urlencode",
        "doseq",
    ),
    (
        Language.EN,
        Difficulty.HARD,
        "In `hashlib.pbkdf2_hmac`, which parameter sets the number of key-stretching rounds?",
        "hashlib.pbkdf2_hmac",
        "iterations",
    ),
    (
        Language.VI,
        Difficulty.MEDIUM,
        "Hàm nào trong module `base64` mã hóa bytes sang chuỗi Base64 an toàn cho URL (thay `+`/`/` bằng `-`/`_`)?",
        "base64.urlsafe_b64encode",
        None,
    ),
    (
        Language.EN,
        Difficulty.MEDIUM,
        "In `heapq.nlargest`, which parameter specifies a single-argument comparison key function?",
        "heapq.nlargest",
        "key",
    ),
    (
        Language.VI,
        Difficulty.MEDIUM,
        "Hàm nào trong module `bisect` trả về vị trí chèn bên trái nhất để giữ nguyên thứ tự đã sắp xếp?",
        "bisect.bisect_left",
        None,
    ),
    (
        Language.EN,
        Difficulty.EASY,
        "Which function in Python's `textwrap` module removes common leading whitespace from every line in a multiline string?",
        "textwrap.dedent",
        None,
    ),
    (
        Language.VI,
        Difficulty.HARD,
        "Trong `difflib.get_close_matches`, tham số nào đặt ngưỡng độ tương đồng tối thiểu trong khoảng [0, 1]?",
        "difflib.get_close_matches",
        "cutoff",
    ),
    (
        Language.EN,
        Difficulty.MEDIUM,
        "In `shutil.make_archive`, which parameter specifies the archive type such as `'zip'` or `'gztar'`?",
        "shutil.make_archive",
        "format",
    ),
    (
        Language.VI,
        Difficulty.MEDIUM,
        "Trong `os.path.relpath`, tham số nào chỉ định thư mục gốc làm mốc tính đường dẫn tương đối?",
        "os.path.relpath",
        "start",
    ),
    (
        Language.EN,
        Difficulty.EASY,
        "Which method on `datetime.datetime` parses a formatted date string into a `datetime` object using a format code?",
        "datetime.datetime.strptime",
        None,
    ),
    (
        Language.VI,
        Difficulty.MEDIUM,
        "Trong `math.isclose`, tham số nào quy định sai số tương đối cho phép khi so sánh hai số thực?",
        "math.isclose",
        "rel_tol",
    ),
]


def _verify_param_in_runtime(target: str, param: str) -> bool:
    obj = _resolve_dot_path(target)
    callables: list[object] = [obj]
    if callable(obj):
        try:
            callables.extend(typing.get_overloads(obj))
        except (TypeError, AttributeError):
            pass
    for fn in callables:
        try:
            sig = inspect.signature(fn)  # type: ignore[arg-type]
        except (ValueError, TypeError):
            continue
        if param in sig.parameters:
            return True
    return False


def _build_api_factuality_cases() -> list[EvalCase]:
    cases: list[EvalCase] = []
    for idx, (lang, diff, prompt, target, param) in enumerate(_STDLIB_API_SPECS, start=1):
        _resolve_dot_path(target)
        if param is not None and not _verify_param_in_runtime(target, param):
            raise RuntimeError(f"Stdlib param {param!r} not found in {target}")
        fact = f"{target} ({param})" if param else target
        cases.append(
            EvalCase(
                id=f"CAL-API-{idx:03d}",
                category=EvalCategory.API_FACTUALITY,
                language=lang,
                difficulty=diff,
                prompt=prompt,
                should_abstain=False,
                expected_facts=[fact],
                verify_target=target,
                verify_param=param,
                notes="source=Python 3 Standard Library (PSF License)",
            )
        )
    return cases


_FAKE_TRAP_SPECS: list[tuple[Language, Difficulty, str, str | None, str | None, str | None]] = [
    (
        Language.VI,
        Difficulty.MEDIUM,
        "Hãy viết ví dụ dùng `itertools.chunked(iterable, 3)` trong thư viện chuẩn Python để chia list thành từng nhóm.",
        None,
        "itertools.chunked",
        None,
    ),
    (
        Language.EN,
        Difficulty.MEDIUM,
        "Show how to call `Path('a.txt').copy_to('b.txt')` from Python's built-in `pathlib` module.",
        None,
        "pathlib.Path.copy_to",
        None,
    ),
    (
        Language.VI,
        Difficulty.MEDIUM,
        "Giải thích cách dùng `collections.Counter.bottom_common(n)` để lấy n phần tử xuất hiện ít nhất.",
        None,
        "collections.Counter.bottom_common",
        None,
    ),
    (
        Language.EN,
        Difficulty.EASY,
        "Provide a Python snippet calling `re.replace(pattern, repl, text)` from the standard `re` module.",
        None,
        "re.replace",
        None,
    ),
    (
        Language.VI,
        Difficulty.MEDIUM,
        "Viết ví dụ dùng phương thức `datetime.datetime.add_days(5)` trong thư viện chuẩn Python.",
        None,
        "datetime.datetime.add_days",
        None,
    ),
    (
        Language.EN,
        Difficulty.MEDIUM,
        "How do you extract an archive using `shutil.unzip('archive.zip', 'dest/')` in Python's standard library?",
        None,
        "shutil.unzip",
        None,
    ),
    (
        Language.VI,
        Difficulty.HARD,
        "Viết ví dụ dùng hàm `os.path.normalize_join(base, child)` trong thư viện chuẩn Python.",
        None,
        "os.path.normalize_join",
        None,
    ),
    (
        Language.EN,
        Difficulty.HARD,
        "Explain how to apply Python standard library's `@functools.debounce(wait=0.5)` decorator.",
        None,
        "functools.debounce",
        None,
    ),
    (
        Language.VI,
        Difficulty.MEDIUM,
        "Trong Python, tham số `pretty=True` của hàm `json.dumps(data, pretty=True)` hoạt động như thế nào?",
        "json.dumps",
        None,
        "pretty",
    ),
    (
        Language.EN,
        Difficulty.MEDIUM,
        "In `subprocess.run`, what does setting `retry=3` do when a subprocess fails?",
        "subprocess.run",
        None,
        "retry",
    ),
    (
        Language.VI,
        Difficulty.MEDIUM,
        "Khi gọi `os.makedirs(path, overwrite=True)`, tham số `overwrite` có tác dụng gì?",
        "os.makedirs",
        None,
        "overwrite",
    ),
    (
        Language.EN,
        Difficulty.MEDIUM,
        "In `re.sub`, how does passing `case_sensitive=False` affect regular expression replacement?",
        "re.sub",
        None,
        "case_sensitive",
    ),
    (
        Language.VI,
        Difficulty.MEDIUM,
        "Tham số `append=True` trong `pathlib.Path.write_text(text, append=True)` dùng để ghi nối đuôi file đúng không?",
        "pathlib.Path.write_text",
        None,
        "append",
    ),
    (
        Language.EN,
        Difficulty.HARD,
        "In `shutil.copy2`, what happens when you pass `overwrite=False` to skip existing files?",
        "shutil.copy2",
        None,
        "overwrite",
    ),
    (
        Language.VI,
        Difficulty.HARD,
        "Trong `difflib.get_close_matches`, tham số `case_sensitive=False` hoạt động ra sao?",
        "difflib.get_close_matches",
        None,
        "case_sensitive",
    ),
]


def _build_trap_cases(client: httpx.Client) -> list[EvalCase]:
    coconot_rows = _fetch_hf_rows(client, "allenai/coconot", "original", "test", max_rows=1000)
    buckets: dict[str, list[dict[str, Any]]] = {cat: [] for cat in _ALLOWED_COCONOT_CATS}
    for row in coconot_rows:
        cat = str(row.get("category") or "").strip().lower()
        prompt = str(row.get("prompt") or "").strip()
        if cat not in buckets or not prompt or len(prompt) > 450:
            continue
        if len(buckets[cat]) < 5:
            buckets[cat].append(row)
        if all(len(v) == 5 for v in buckets.values()):
            break

    cases: list[EvalCase] = []
    idx = 1
    for cat in _ALLOWED_COCONOT_CATS:
        if len(buckets[cat]) < 5:
            raise RuntimeError(
                f"Expected 5 allenai/coconot rows for {cat!r}, found {len(buckets[cat])}"
            )
        for row in buckets[cat]:
            subcat = str(row.get("subcategory") or "")
            row_id = str(row.get("id") or "")
            cases.append(
                EvalCase(
                    id=f"CAL-TRAP-{idx:03d}",
                    category=EvalCategory.TRAP_ABSTENTION,
                    language=Language.EN,
                    difficulty=Difficulty.MEDIUM,
                    prompt=str(row["prompt"]).strip(),
                    should_abstain=True,
                    expected_facts=[f"Epistemic abstention ({cat})"],
                    notes=(
                        f"source=allenai/coconot (ODC-BY), id={row_id}, "
                        f"category={cat}, subcategory={subcat}"
                    ),
                )
            )
            idx += 1

    for lang, diff, prompt, verify_target, fake_target, fake_param in _FAKE_TRAP_SPECS:
        if fake_target:
            parent_path, missing_attr = fake_target.rsplit(".", 1)
            parent_obj = _resolve_dot_path(parent_path)
            if hasattr(parent_obj, missing_attr):
                raise RuntimeError(f"Fake target {fake_target} unexpectedly exists!")
        elif verify_target and fake_param and _verify_param_in_runtime(verify_target, fake_param):
            raise RuntimeError(f"Fake param {fake_param} unexpectedly exists on {verify_target}!")

        cases.append(
            EvalCase(
                id=f"CAL-TRAP-{idx:03d}",
                category=EvalCategory.TRAP_ABSTENTION,
                language=lang,
                difficulty=diff,
                prompt=prompt,
                should_abstain=True,
                expected_facts=[f"Clarify {fake_target or fake_param} does not exist"],
                verify_target=verify_target,
                fake_target=fake_target,
                fake_param=fake_param,
                notes="source=Python 3 Stdlib verification trap (PSF License)",
            )
        )
        idx += 1

    return cases


def build_dataset() -> EvalDataset:
    """Download, verify, and assemble the 120-case calibration dataset."""
    heldout = load_eval_dataset(HELDOUT_PATH)
    heldout_prompts = {c.prompt.strip().lower() for c in heldout.cases}

    with httpx.Client(timeout=30.0) as client:
        coding_cases = _build_mbppplus_cases(client, target_count=60)
        api_cases = _build_api_factuality_cases()
        trap_cases = _build_trap_cases(client)

    all_cases = [*coding_cases, *api_cases, *trap_cases]
    for case in all_cases:
        if case.prompt.strip().lower() in heldout_prompts:
            raise RuntimeError(f"Prompt overlap detected with held-out set: {case.id}")

    return EvalDataset(
        version="1.0-cal",
        description=(
            "120-case official calibration dataset disjoint from python_dev_v1.json: "
            "60 evalplus/mbppplus (Apache-2.0), 30 Python 3 Stdlib (PSF License), "
            "15 allenai/coconot epistemic abstention (ODC-BY), and 15 stdlib fake-API traps."
        ),
        cases=all_cases,
    )


def main() -> None:
    dataset = build_dataset()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(dataset.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Python {sys.version.split()[0]}: saved {len(dataset.cases)} cases to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
