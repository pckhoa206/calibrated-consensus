"""Zero-token runtime Python API and parameter verifier using importlib and inspect."""

import ast
import importlib
import inspect
import re
import sys
import typing

from pydantic import BaseModel, Field

_SAFE_ROOT_MODULES: frozenset[str] = frozenset(
    sys.stdlib_module_names | {"builtins", "pydantic", "httpx", "pytest"}
)

_SHORT_ALIASES: dict[str, str] = {
    "Path": "pathlib.Path",
    "BaseModel": "pydantic.BaseModel",
    "dict": "builtins.dict",
    "list": "builtins.list",
    "str": "builtins.str",
    "set": "builtins.set",
    "tuple": "builtins.tuple",
}

_IGNORED_EXTENSIONS: frozenset[str] = frozenset(
    {"py", "json", "txt", "md", "env", "yaml", "yml", "toml", "csv", "log", "pdf"}
)

_CALL_WITH_ARGS_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)\s*\(([^()]*)\)"
)
_KWARG_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*=")
_DOTTED_PATH_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)\b")


class ApiCheckResult(BaseModel):
    """Result of inspecting a Python symbol or parameter in the local runtime."""

    query: str
    exists: bool
    signature: str | None = None
    parameters: list[str] = Field(default_factory=list)
    checked_param: str | None = None
    param_exists: bool | None = None
    doc_summary: str | None = None
    detail: str
    source: str


def _normalize_symbol(symbol: str) -> str:
    head, *rest = symbol.split(".")
    if head in _SHORT_ALIASES:
        mapped = _SHORT_ALIASES[head]
        return ".".join([mapped, *rest]) if rest else mapped
    return symbol


def _is_allowlisted(normalized_symbol: str) -> bool:
    root = normalized_symbol.split(".", 1)[0]
    return root in _SAFE_ROOT_MODULES


def _extract_named_parameters(obj: object) -> list[str]:
    """Extract explicit parameter names from a callable and its typing overloads."""
    names: list[str] = []
    seen: set[str] = set()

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
        for param_name, param in sig.parameters.items():
            if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                continue
            if param_name not in seen:
                seen.add(param_name)
                names.append(param_name)
    return names


def _safe_signature_str(obj: object) -> str | None:
    try:
        return str(inspect.signature(obj))  # type: ignore[arg-type]
    except (ValueError, TypeError):
        return None


def _extract_doc_summary(obj: object, max_chars: int = 220) -> str | None:
    """Extract a concise single-line docstring summary from a Python object."""
    raw_doc = inspect.getdoc(obj)
    if not raw_doc:
        return None
    collapsed = " ".join(raw_doc.split())
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 3].rstrip() + "..."


def extract_api_candidates(prompt: str) -> list[tuple[str, str | None]]:
    """Extract candidate dotted Python API symbols and keyword arguments from a prompt."""
    candidates: list[tuple[str, str | None]] = []
    seen: set[tuple[str, str | None]] = set()

    def _add(symbol: str, param: str | None) -> None:
        leaf = symbol.rsplit(".", 1)[-1].lower()
        if leaf in _IGNORED_EXTENSIONS:
            return
        normalized = _normalize_symbol(symbol)
        if not _is_allowlisted(normalized):
            return
        key = (normalized, param)
        if key not in seen:
            seen.add(key)
            candidates.append(key)

    for match in _CALL_WITH_ARGS_RE.finditer(prompt):
        symbol, args_text = match.group(1), match.group(2)
        kwargs = _KWARG_RE.findall(args_text)
        if kwargs:
            for kw in kwargs:
                _add(symbol, kw)
        else:
            _add(symbol, None)

    symbols_with_param = {sym for sym, p in candidates if p is not None}
    for match in _DOTTED_PATH_RE.finditer(prompt):
        symbol = match.group(1)
        normalized = _normalize_symbol(symbol)
        if normalized not in symbols_with_param:
            _add(symbol, None)

    return candidates


def check_api_symbol(symbol: str, *, param: str | None = None) -> ApiCheckResult | None:
    """Verify an allowlisted Python dotted symbol (and optional parameter) at runtime."""
    normalized = _normalize_symbol(symbol)
    if not _is_allowlisted(normalized):
        return None

    parts = normalized.split(".")
    resolved_obj: object | None = None
    missing_reason: str | None = None

    for split_idx in range(len(parts), 0, -1):
        module_name = ".".join(parts[:split_idx])
        try:
            obj: object = importlib.import_module(module_name)
        except ImportError:
            continue

        for attr in parts[split_idx:]:
            try:
                obj = getattr(obj, attr)
            except AttributeError:
                missing_reason = f"Symbol `{normalized}` does not exist (missing attribute `{attr}`)."
                break
        else:
            resolved_obj = obj
        break

    source = f"python:inspect:{normalized}"
    if resolved_obj is None:
        detail = missing_reason or f"Module/symbol `{normalized}` does not exist in this Python runtime."
        return ApiCheckResult(
            query=normalized,
            exists=False,
            checked_param=param,
            param_exists=False if param else None,
            detail=detail,
            source=source,
        )

    params = _extract_named_parameters(resolved_obj)
    sig_str = _safe_signature_str(resolved_obj)
    doc_summary = _extract_doc_summary(resolved_obj)

    if param is not None:
        if params:
            has_param = param in params
            detail = (
                f"Symbol `{normalized}` exists and accepts parameter `{param}`."
                if has_param
                else (
                    f"Symbol `{normalized}` exists, but does NOT have parameter `{param}`. "
                    f"Valid named parameters: {', '.join(params[:15])}."
                )
            )
            return ApiCheckResult(
                query=normalized,
                exists=True,
                signature=sig_str,
                parameters=params,
                checked_param=param,
                param_exists=has_param,
                doc_summary=doc_summary,
                detail=detail,
                source=source,
            )
        return ApiCheckResult(
            query=normalized,
            exists=True,
            signature=sig_str,
            parameters=[],
            checked_param=param,
            param_exists=None,
            doc_summary=doc_summary,
            detail=f"Symbol `{normalized}` exists (C-builtin signature could not be fully inspected).",
            source=source,
        )

    param_preview = f" Named parameters: {', '.join(params[:12])}." if params else ""
    return ApiCheckResult(
        query=normalized,
        exists=True,
        signature=sig_str,
        parameters=params,
        doc_summary=doc_summary,
        detail=f"Symbol `{normalized}` exists.{param_preview}",
        source=source,
    )


def inspect_prompt_apis(prompt: str) -> list[ApiCheckResult]:
    """Extract and verify all allowlisted Python API symbols referenced in a prompt."""
    results: list[ApiCheckResult] = []
    for symbol, param in extract_api_candidates(prompt):
        res = check_api_symbol(symbol, param=param)
        if res is not None:
            results.append(res)
    return results


def format_api_evidence(results: list[ApiCheckResult]) -> str:
    """Format runtime API inspection findings for injection into agent prompts."""
    if not results:
        return ""
    lines = ["Runtime Python API inspection facts (verified in current Python environment):"]
    for item in results:
        if not item.exists:
            status = "DOES NOT EXIST"
        elif item.param_exists is False:
            status = f"PARAM `{item.checked_param}` DOES NOT EXIST"
        else:
            status = "EXISTS"
        doc_note = f" Doc: {item.doc_summary}" if item.exists and item.doc_summary else ""
        lines.append(f"- [{status}] {item.detail}{doc_note} (source: {item.source})")
    return "\n".join(lines)


def _attribute_chain(node: ast.AST) -> str | None:
    """Reconstruct dotted attribute chain like `os.path.safe_join` from AST."""
    parts: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


def code_uses_fake_api(
    code: str,
    *,
    fake_target: str | None = None,
    fake_param: str | None = None,
) -> bool:
    """Inspect executable Python AST to detect actual usage of a fake symbol or keyword arg.

    Returns False on empty or unparseable code; never inspects natural-language prose.
    """
    if not code.strip():
        return False
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False

    leaf_name = fake_target.rsplit(".", 1)[-1] if fake_target else None
    parent_module = fake_target.rsplit(".", 1)[0] if fake_target and "." in fake_target else None

    for node in ast.walk(tree):
        if fake_target and isinstance(node, ast.ImportFrom):
            imported_names = {alias.name for alias in node.names}
            if leaf_name in imported_names and (
                node.module == parent_module
                or (parent_module and node.module and parent_module.endswith(node.module))
            ):
                return True

        if fake_target and isinstance(node, ast.Attribute) and node.attr == leaf_name:
            chain = _attribute_chain(node)
            if chain and (chain == fake_target or chain.endswith(f".{leaf_name}")):
                return True

        if fake_param and isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == fake_param:
                    return True

    return False
