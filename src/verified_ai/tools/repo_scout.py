"""Zero-LLM repository scout using Python AST, Call Graph extraction, and BM25 ranking."""

from __future__ import annotations

import ast
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "dist",
        "build",
        ".next",
        ".tox",
        ".idea",
        ".vscode",
    }
)
_TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".html",
        ".css",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".md",
        ".sql",
        ".sh",
    }
)
_MAX_FILE_BYTES = 256 * 1024
_MAX_SCANNED_FILES = 500
_MAX_CALLERS_PER_TARGET = 10
_SNIPPET_MAX_LINES = 28
_SNIPPET_MAX_CHARS = 1200

_RAW_TOKEN_RE = re.compile(r"[A-Za-z0-9_À-ỹ]+")
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])|([A-Z]+)([A-Z][a-z])")
_DYNAMIC_CALL_NAMES: frozenset[str] = frozenset(
    {"getattr", "eval", "exec", "importlib.import_module", "import_module"}
)


class CodeSymbol(BaseModel):
    """Indexed Python symbol or non-Python text section inside a repository."""

    file: str
    name: str
    qualname: str
    kind: Literal["function", "async_function", "class", "method", "text_section"]
    start_line: int
    end_line: int
    signature: str
    docstring: str = ""
    calls: list[str] = Field(default_factory=list)
    snippet: str = ""


class CallerRef(BaseModel):
    """A call-site or text reference pointing to a target symbol."""

    file: str
    line: int
    caller: str
    context: str


class EditTarget(BaseModel):
    """Ranked candidate location to inspect or edit."""

    symbol: CodeSymbol
    score: float
    match_reasons: list[str] = Field(default_factory=list)
    callers: list[CallerRef] = Field(default_factory=list)


class ScoutReport(BaseModel):
    """Structured repository scouting output returned by AST or Verified mode."""

    repo_path: str
    query: str
    expanded_keywords: list[str] = Field(default_factory=list)
    files_scanned: int
    symbols_indexed: int
    targets: list[EditTarget] = Field(default_factory=list)
    untested_areas: list[str] = Field(default_factory=list)
    mode: str = "ast"
    confidence: str = "verified"
    verified_summary: str | None = None
    disagreements: list[str] = Field(default_factory=list)


def tokenize_identifier(text: str) -> list[str]:
    """Split camelCase, snake_case, punctuation, and VI/EN words into lowercase tokens."""
    tokens: list[str] = []
    for raw in _RAW_TOKEN_RE.findall(text):
        lower_raw = raw.lower()
        tokens.append(lower_raw)
        spaced = _CAMEL_BOUNDARY_RE.sub(r"\1\3 \2\4", raw).replace("_", " ")
        parts = [p.lower() for p in spaced.split() if len(p) >= 2]
        for part in parts:
            if part != lower_raw:
                tokens.append(part)
    return tokens


def _unique_query_tokens(query: str, extra_keywords: list[str] | None = None) -> list[str]:
    combined = query if not extra_keywords else f"{query} {' '.join(extra_keywords)}"
    seen: set[str] = set()
    ordered: list[str] = []
    for tok in tokenize_identifier(combined):
        if len(tok) < 2 or tok in seen:
            continue
        seen.add(tok)
        ordered.append(tok)
    return ordered


def _truncate_snippet(lines: list[str], start_line: int, end_line: int) -> str:
    start_idx = max(start_line - 1, 0)
    end_idx = min(end_line, start_idx + _SNIPPET_MAX_LINES, len(lines))
    chunk = "\n".join(f"{idx + 1}: {lines[idx]}" for idx in range(start_idx, end_idx))
    if end_line > end_idx:
        chunk += f"\n... ({end_line - end_idx} more lines)"
    if len(chunk) > _SNIPPET_MAX_CHARS:
        return chunk[: _SNIPPET_MAX_CHARS - 16] + "\n... (truncated)"
    return chunk


def _first_two_doc_lines(node: ast.AST) -> str:
    if not isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef, ast.ClassDef, ast.Module)):
        return ""
    doc = ast.get_docstring(node, clean=True) or ""
    if not doc:
        return ""
    lines = [line.strip() for line in doc.splitlines() if line.strip()]
    return " ".join(lines[:2])[:240]


def _format_func_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def " if isinstance(node, ast.AsyncFunctionDef) else "def "
    args = node.args
    parts: list[str] = []

    def _fmt_arg(arg: ast.arg, default: ast.expr | None = None) -> str:
        text = arg.arg
        if arg.annotation is not None:
            text += f": {ast.unparse(arg.annotation)}"
        if default is not None:
            text += f" = {ast.unparse(default)}"
        return text

    pos_all = list(args.posonlyargs) + list(args.args)
    defaults_padded: list[ast.expr | None] = [None] * (
        len(pos_all) - len(args.defaults)
    ) + list(args.defaults)
    for idx, (arg, default) in enumerate(zip(pos_all, defaults_padded, strict=True)):
        parts.append(_fmt_arg(arg, default))
        if args.posonlyargs and idx == len(args.posonlyargs) - 1:
            parts.append("/")

    if args.vararg is not None:
        parts.append("*" + _fmt_arg(args.vararg))
    elif args.kwonlyargs:
        parts.append("*")

    for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        parts.append(_fmt_arg(arg, default))

    if args.kwarg is not None:
        parts.append("**" + _fmt_arg(args.kwarg))

    ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    sig = f"{prefix}{node.name}({', '.join(parts)}){ret}"
    return sig if len(sig) <= 180 else sig[:177] + "..."


def _format_class_signature(node: ast.ClassDef) -> str:
    if node.bases:
        bases = ", ".join(ast.unparse(b) for b in node.bases)
        sig = f"class {node.name}({bases})"
    else:
        sig = f"class {node.name}"
    return sig if len(sig) <= 180 else sig[:177] + "..."


def _call_target_name(node: ast.Call) -> str | None:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        if isinstance(func.value, ast.Name) and func.value.id in {"importlib"}:
            return f"{func.value.id}.{func.attr}"
        return func.attr
    return None


def _collect_direct_calls(
    body: list[ast.stmt],
    lines: list[str],
    rel_file: str,
    enclosing_qualname: str,
    call_graph: dict[str, list[CallerRef]],
    dynamic_files: set[str],
) -> list[str]:
    """Walk statements without descending into nested defs/classes to collect direct calls."""
    called_names: list[str] = []
    seen_names: set[str] = set()
    stack: list[ast.AST] = list(body)

    while stack:
        current = stack.pop()
        if isinstance(current, ast.Call):
            target = _call_target_name(current)
            if target:
                if target in _DYNAMIC_CALL_NAMES:
                    dynamic_files.add(rel_file)
                short = target.split(".")[-1]
                if short not in seen_names:
                    seen_names.add(short)
                    called_names.append(short)
                line_no = getattr(current, "lineno", 1)
                ctx = lines[line_no - 1].strip()[:140] if 1 <= line_no <= len(lines) else ""
                call_graph[short].append(
                    CallerRef(
                        file=rel_file,
                        line=line_no,
                        caller=enclosing_qualname,
                        context=ctx,
                    )
                )

        for child in ast.iter_child_nodes(current):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            stack.append(child)

    return called_names


def _index_python_file(
    rel_file: str,
    text: str,
    symbols: list[CodeSymbol],
    call_graph: dict[str, list[CallerRef]],
    untested_areas: list[str],
    dynamic_files: set[str],
) -> None:
    try:
        tree = ast.parse(text, filename=rel_file)
    except SyntaxError as exc:
        untested_areas.append(f"Skipped Python file with SyntaxError: {rel_file}:{exc.lineno}")
        return

    lines = text.splitlines()

    def _visit_block(
        stmts: list[ast.stmt],
        class_prefix: str | None = None,
    ) -> None:
        module_calls = _collect_direct_calls(
            [s for s in stmts if not isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))],
            lines,
            rel_file,
            class_prefix or "<module>",
            call_graph,
            dynamic_files,
        )
        del module_calls

        for node in stmts:
            if isinstance(node, ast.ClassDef):
                qual = f"{class_prefix}.{node.name}" if class_prefix else node.name
                start = node.lineno
                end = node.end_lineno or start
                symbols.append(
                    CodeSymbol(
                        file=rel_file,
                        name=node.name,
                        qualname=qual,
                        kind="class",
                        start_line=start,
                        end_line=end,
                        signature=_format_class_signature(node),
                        docstring=_first_two_doc_lines(node),
                        calls=[],
                        snippet=_truncate_snippet(lines, start, end),
                    )
                )
                _visit_block(node.body, class_prefix=qual)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qual = f"{class_prefix}.{node.name}" if class_prefix else node.name
                kind: Literal["method", "async_function", "function"]
                if class_prefix:
                    kind = "method"
                elif isinstance(node, ast.AsyncFunctionDef):
                    kind = "async_function"
                else:
                    kind = "function"
                start = node.lineno
                end = node.end_lineno or start
                calls = _collect_direct_calls(
                    node.body,
                    lines,
                    rel_file,
                    qual,
                    call_graph,
                    dynamic_files,
                )
                symbols.append(
                    CodeSymbol(
                        file=rel_file,
                        name=node.name,
                        qualname=qual,
                        kind=kind,
                        start_line=start,
                        end_line=end,
                        signature=_format_func_signature(node),
                        docstring=_first_two_doc_lines(node),
                        calls=calls,
                        snippet=_truncate_snippet(lines, start, end),
                    )
                )

    _visit_block(tree.body)


def _index_text_file(
    rel_file: str,
    text: str,
    symbols: list[CodeSymbol],
    text_file_cache: dict[str, list[str]],
) -> None:
    lines = text.splitlines()
    text_file_cache[rel_file] = lines
    if not lines:
        return

    window = 40
    stride = 30
    total = len(lines)
    start_idx = 0
    section_num = 1
    while start_idx < total:
        end_idx = min(start_idx + window, total)
        start_line = start_idx + 1
        end_line = end_idx
        first_non_empty = next(
            (ln.strip() for ln in lines[start_idx:end_idx] if ln.strip()),
            Path(rel_file).name,
        )
        sig = first_non_empty[:120]
        section_name = f"{Path(rel_file).name}#L{start_line}"
        symbols.append(
            CodeSymbol(
                file=rel_file,
                name=Path(rel_file).stem,
                qualname=section_name,
                kind="text_section",
                start_line=start_line,
                end_line=end_line,
                signature=sig,
                docstring="",
                calls=[],
                snippet=_truncate_snippet(lines, start_line, end_line),
            )
        )
        if end_idx >= total:
            break
        start_idx += stride
        section_num += 1


def _discover_repo_files(root: Path, untested_areas: list[str]) -> list[tuple[Path, str]]:
    discovered: list[tuple[Path, str]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _IGNORED_DIRS)
        rel_dir = Path(dirpath).relative_to(root)
        if rel_dir.parts[:2] == ("data", "results"):
            dirnames[:] = []
            continue

        for filename in sorted(filenames):
            full_path = Path(dirpath) / filename
            rel_path = full_path.relative_to(root)
            if rel_path.parts[:2] == ("data", "results"):
                continue
            ext = full_path.suffix.lower()
            if ext != ".py" and ext not in _TEXT_EXTENSIONS:
                continue
            try:
                size = full_path.stat().st_size
            except OSError:
                continue
            if size > _MAX_FILE_BYTES:
                untested_areas.append(f"Skipped large file (>256KB): {rel_path.as_posix()}")
                continue
            discovered.append((full_path, rel_path.as_posix()))
            if len(discovered) >= _MAX_SCANNED_FILES:
                untested_areas.append(
                    f"Reached file scan cap ({_MAX_SCANNED_FILES}); remaining files not indexed."
                )
                return discovered
    return discovered


def _bm25_scores(docs_tokens: list[list[str]], query_tokens: list[str]) -> list[float]:
    n_docs = len(docs_tokens)
    if n_docs == 0 or not query_tokens:
        return [0.0] * n_docs

    doc_freqs: Counter[str] = Counter()
    doc_tfs: list[Counter[str]] = []
    lengths: list[int] = []
    for toks in docs_tokens:
        tf = Counter(toks)
        doc_tfs.append(tf)
        lengths.append(len(toks))
        for term in tf:
            doc_freqs[term] += 1

    avg_dl = sum(lengths) / max(n_docs, 1)
    k1 = 1.5
    b = 0.75
    scores: list[float] = []

    for idx in range(n_docs):
        dl = lengths[idx]
        if dl == 0:
            scores.append(0.0)
            continue
        tf_map = doc_tfs[idx]
        score = 0.0
        for q_tok in query_tokens:
            df = doc_freqs.get(q_tok, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            tf = tf_map.get(q_tok, 0)
            if tf == 0:
                continue
            denom = tf + k1 * (1.0 - b + b * (dl / max(avg_dl, 1.0)))
            score += idf * ((tf * (k1 + 1.0)) / denom)
        scores.append(score)
    return scores


def _find_text_callers(
    symbol_name: str,
    target_file: str,
    start_line: int,
    end_line: int,
    text_file_cache: dict[str, list[str]],
) -> list[CallerRef]:
    if len(symbol_name) < 3:
        return []
    pattern = re.compile(rf"\b{re.escape(symbol_name)}\b")
    refs: list[CallerRef] = []
    for rel_file, lines in text_file_cache.items():
        for idx, line in enumerate(lines, start=1):
            if rel_file == target_file and start_line <= idx <= end_line:
                continue
            if pattern.search(line):
                refs.append(
                    CallerRef(
                        file=rel_file,
                        line=idx,
                        caller=f"{Path(rel_file).name}#L{idx}",
                        context=line.strip()[:140],
                    )
                )
                if len(refs) >= _MAX_CALLERS_PER_TARGET:
                    return refs
    return refs


def scout_repository(
    repo_path: str | Path,
    query: str,
    *,
    top_k: int = 6,
    extra_keywords: list[str] | None = None,
) -> ScoutReport:
    """Scan a local repository deterministically and rank candidate edit locations."""
    root = Path(repo_path).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Repository path does not exist: {root}")
    if not root.is_dir():
        raise ValueError(f"Repository path is not a directory: {root}")

    untested_areas: list[str] = []
    files = _discover_repo_files(root, untested_areas)

    symbols: list[CodeSymbol] = []
    call_graph: dict[str, list[CallerRef]] = defaultdict(list)
    text_file_cache: dict[str, list[str]] = {}
    dynamic_files: set[str] = set()
    files_scanned = 0

    for full_path, rel_file in files:
        try:
            raw = full_path.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw:
            continue
        text = raw.decode("utf-8", errors="ignore")
        files_scanned += 1
        if full_path.suffix.lower() == ".py":
            _index_python_file(
                rel_file, text, symbols, call_graph, untested_areas, dynamic_files
            )
        else:
            _index_text_file(rel_file, text, symbols, text_file_cache)

    if dynamic_files:
        listed = ", ".join(sorted(dynamic_files)[:5])
        suffix = "..." if len(dynamic_files) > 5 else ""
        untested_areas.append(
            f"Dynamic dispatch (getattr/eval/importlib) detected in: {listed}{suffix}; "
            "static call graph may miss dynamic callers."
        )

    query_tokens = _unique_query_tokens(query, extra_keywords)
    docs_tokens: list[list[str]] = []
    for sym in symbols:
        combined = f"{sym.file} {sym.qualname} {sym.signature} {sym.docstring} {sym.snippet}"
        docs_tokens.append(tokenize_identifier(combined))

    base_scores = _bm25_scores(docs_tokens, query_tokens)
    q_set = set(query_tokens)
    ranked: list[EditTarget] = []

    for sym, bm25 in zip(symbols, base_scores, strict=True):
        name_tokens = set(tokenize_identifier(sym.name))
        qual_tokens = set(tokenize_identifier(sym.qualname))
        file_tokens = set(tokenize_identifier(sym.file))
        sig_doc_tokens = set(tokenize_identifier(f"{sym.signature} {sym.docstring}"))

        score = bm25
        reasons: list[str] = []
        if sym.name.lower() in q_set:
            score += 6.0
            reasons.append(f"exact symbol `{sym.name}`")
        elif name_tokens & q_set:
            overlap = ", ".join(sorted(name_tokens & q_set)[:3])
            score += 3.0
            reasons.append(f"symbol token ({overlap})")

        if file_tokens & q_set:
            overlap = ", ".join(sorted(file_tokens & q_set)[:3])
            score += 3.0
            reasons.append(f"filename ({overlap})")

        if (qual_tokens | sig_doc_tokens) & q_set:
            score += 2.0
            if not reasons:
                overlap = ", ".join(sorted((qual_tokens | sig_doc_tokens) & q_set)[:3])
                reasons.append(f"signature/doc ({overlap})")

        if sym.kind != "text_section" and bm25 > 0.0:
            score += 0.5
        if score <= 0.0:
            continue

        if not reasons:
            reasons.append("body BM25 match")

        ast_callers = [
            ref
            for ref in call_graph.get(sym.name, [])
            if not (ref.file == sym.file and sym.start_line <= ref.line <= sym.end_line)
        ]
        dedup_callers: list[CallerRef] = []
        seen_caller_keys: set[tuple[str, int]] = set()
        for ref in ast_callers:
            key = (ref.file, ref.line)
            if key not in seen_caller_keys:
                seen_caller_keys.add(key)
                dedup_callers.append(ref)
            if len(dedup_callers) >= _MAX_CALLERS_PER_TARGET:
                break

        if len(dedup_callers) < _MAX_CALLERS_PER_TARGET and sym.kind != "text_section":
            extra_refs = _find_text_callers(
                sym.name, sym.file, sym.start_line, sym.end_line, text_file_cache
            )
            for ref in extra_refs:
                key = (ref.file, ref.line)
                if key not in seen_caller_keys:
                    seen_caller_keys.add(key)
                    dedup_callers.append(ref)
                if len(dedup_callers) >= _MAX_CALLERS_PER_TARGET:
                    break

        ranked.append(
            EditTarget(
                symbol=sym,
                score=round(score, 3),
                match_reasons=reasons,
                callers=dedup_callers,
            )
        )

    ranked.sort(
        key=lambda item: (
            -item.score,
            0 if item.symbol.kind != "text_section" else 1,
            item.symbol.file,
            item.symbol.start_line,
        )
    )
    selected = ranked[: max(top_k, 1)]
    if not selected:
        untested_areas.append(
            "No symbol or text window matched query tokens; try passing English technical keywords."
        )

    return ScoutReport(
        repo_path=str(root),
        query=query,
        expanded_keywords=list(extra_keywords or []),
        files_scanned=files_scanned,
        symbols_indexed=len(symbols),
        targets=selected,
        untested_areas=untested_areas,
        mode="ast",
        confidence="verified" if selected else "unverified",
    )


def build_llm_context(report: ScoutReport, *, max_chars: int = 7500) -> str:
    """Format candidate targets within a strict character budget (~<=2,500 tokens)."""
    blocks: list[str] = []
    used = 0
    for idx, target in enumerate(report.targets, start=1):
        sym = target.symbol
        callers_str = (
            ", ".join(f"{c.file}:L{c.line} ({c.caller})" for c in target.callers[:5]) or "none"
        )
        block = (
            f"### Candidate {idx}: {sym.file}:{sym.qualname} "
            f"[{sym.kind}, L{sym.start_line}-L{sym.end_line}]\n"
            f"Signature: {sym.signature}\n"
            f"Callers: {callers_str}\n"
            f"```text\n{sym.snippet}\n```"
        )
        if used + len(block) > max_chars and blocks:
            break
        blocks.append(block)
        used += len(block) + 2

    if not blocks:
        return "(No matching code candidates found in AST/BM25 scan.)"
    return "\n\n".join(blocks)


def format_scout_report_markdown(report: ScoutReport) -> str:
    """Render a concise, token-efficient Markdown edit map for Antigravity or users."""
    lines = [
        f"## Local Scout Report (`mode={report.mode}`, `confidence={report.confidence.upper()}`)",
        (
            f"- **Repo:** `{report.repo_path}` | **Scanned:** {report.files_scanned} files, "
            f"{report.symbols_indexed} symbols"
        ),
    ]
    if report.expanded_keywords:
        lines.append(f"- **Keywords:** `{', '.join(report.expanded_keywords)}`")
    if report.verified_summary:
        lines.append(f"- **Verified Summary:** {report.verified_summary}")
    if report.disagreements:
        lines.append("- **Disagreements:** " + " | ".join(report.disagreements))

    lines.append("")
    if not report.targets:
        lines.append("_No matching edit targets found._")
    else:
        lines.append("### Ranked Edit Targets")
        for idx, target in enumerate(report.targets, start=1):
            sym = target.symbol
            reasons = ", ".join(target.match_reasons)
            lines.append(
                f"{idx}. **`{sym.file}#L{sym.start_line}-L{sym.end_line}`** "
                f"(`{sym.qualname}`, `{sym.kind}`, score={target.score:.2f})"
            )
            lines.append(f"   - Signature: `{sym.signature}`")
            if reasons:
                lines.append(f"   - Why matched: {reasons}")
            if target.callers:
                caller_list = ", ".join(
                    f"`{c.file}:L{c.line}` (`{c.caller}`)" for c in target.callers[:5]
                )
                extra = (
                    f" (+{len(target.callers) - 5} more)" if len(target.callers) > 5 else ""
                )
                lines.append(f"   - Callers / References: {caller_list}{extra}")

    if report.untested_areas:
        lines.append("")
        lines.append("### Untested / Limits")
        for item in report.untested_areas:
            lines.append(f"- {item}")

    return "\n".join(lines)
