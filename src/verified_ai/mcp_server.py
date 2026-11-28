"""MCP stdio server exposing Calibrated Consensus Local Scout & Python verification tools."""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from verified_ai.agents.scout_agent import VerifiedRepoScout
from verified_ai.tools.api_inspector import format_api_evidence, inspect_prompt_apis
from verified_ai.tools.repo_scout import format_scout_report_markdown
from verified_ai.tools.sandbox import run_python_sandbox

mcp = MCPServer(
    "calibrated-consensus",
    instructions=(
        "Token-saving Local Scout and Python runtime verification tools. "
        "Prefer `locate_edit_targets` with `mode='ast'` (0 LLM, 0 RAM, <50ms) to find exact "
        "`file:line` edit locations and callers before scanning repositories."
    ),
)


@mcp.tool()
async def locate_edit_targets(
    repo_path: str,
    query: str,
    mode: str = "ast",
    top_k: int = 6,
    keywords: list[str] | None = None,
) -> str:
    """Find candidate file:line edit locations and call-graph callers inside a local repository.

    - `mode="ast"` (default): deterministic Python AST + BM25 + Call Graph (<50ms, 0 LLM, 0 RAM).
    - `mode="verified"`: expands query keywords and cross-checks top candidates with 2 models
      (automatically falls back to AST if Ollama / remote backend is offline).
    """
    scout = VerifiedRepoScout()
    report = await scout.locate(
        repo_path,
        query,
        mode=mode,
        top_k=top_k,
        extra_keywords=keywords,
    )
    return format_scout_report_markdown(report)


@mcp.tool()
async def ask_project(
    repo_path: str,
    question: str,
    mode: str = "fast",
    top_k: int = 5,
) -> str:
    """Answer a question about a local repository grounded in AST-retrieved snippets.

    Runs `fast`, `standard`, or `deep` verification via Ollama or `CALIBRATED_REMOTE_URL`
    and cites `file:line` sources plus disagreements and untested areas.
    """
    scout = VerifiedRepoScout()
    resp = await scout.ask_project(
        repo_path,
        question,
        mode=mode,
        top_k=top_k,
    )
    lines = [
        f"Confidence: {resp.confidence.value.upper()} ({resp.confidence_score:.2f})",
        "",
        resp.answer,
    ]
    if resp.code:
        lines.extend(["", "```python", resp.code, "```"])
    if resp.disagreements:
        lines.extend(["", "Disagreements:", *[f"- {d}" for d in resp.disagreements]])
    if resp.claims:
        sources = [f"- {c.source}: {c.text}" for c in resp.claims if c.source]
        if sources:
            lines.extend(["", "Grounded Sources:", *sources[:8]])
    if resp.untested_areas:
        lines.extend(["", "Untested / Limits:", *[f"- {u}" for u in resp.untested_areas]])
    return "\n".join(lines)


@mcp.tool()
def verify_python_api(prompt: str) -> str:
    """Verify Python standard library / installed API symbols and parameters at 0 LLM tokens."""
    results = inspect_prompt_apis(prompt)
    if not results:
        return "No allowlisted dotted Python API symbols detected in prompt."
    return format_api_evidence(results)


@mcp.tool()
def run_python_check(code: str, tests: str = "") -> str:
    """Execute standalone Python code and optional assertions in an isolated `python -I` sandbox."""
    result = run_python_sandbox(code, tests)
    status = "PASSED" if result.passed else f"FAILED (exit={result.exit_code})"
    parts = [f"Sandbox Status: {status} ({result.duration_ms:.1f} ms)"]
    if result.stdout:
        parts.append(f"stdout:\n{result.stdout}")
    if result.stderr:
        parts.append(f"stderr:\n{result.stderr}")
    if result.untested_areas:
        parts.append("Untested: " + "; ".join(result.untested_areas))
    return "\n\n".join(parts)


if __name__ == "__main__":
    mcp.run(transport="stdio")
