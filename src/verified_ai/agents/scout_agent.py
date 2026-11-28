"""Verified repository scout and project Q&A agent backed by AST + optional 2-model debate."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from verified_ai.agents.consensus import MultiAgentConsensus
from verified_ai.config import load_settings
from verified_ai.llm import LLMClient, Message, OllamaClient
from verified_ai.schemas import (
    Claim,
    ClaimStatus,
    ConfidenceLevel,
    VerificationMode,
    VerifiedResponse,
)
from verified_ai.tools.repo_scout import (
    EditTarget,
    ScoutReport,
    build_llm_context,
    format_scout_report_markdown,
    scout_repository,
)
from verified_ai.tools.sandbox import extract_python_code

_KEYWORD_EXPANDER_PROMPT = """Extract 5 to 8 concise English Python code search keywords (identifiers, module names, technical terms) for finding the relevant code in a repository.
Return ONLY valid JSON: {"keywords": ["term1", "term2"]}."""

_SCOUT_VERIFIER_PROMPT = """You are a code localization verifier. Given a query and repository AST/BM25 candidates, select the most relevant candidates to inspect or edit.
Only pick from the provided candidates (`file:qualname`). Never invent file paths or line numbers.
Return ONLY valid JSON: {"selected_targets": ["file:qualname"], "summary": "short 1-2 sentence rationale", "untested_areas": ["any missing check or ambiguity"]}."""

_OFFLINE_FALLBACK_NOTE = (
    "LLM backend offline — fell back to deterministic AST scout (0 LLM)."
)


def _extract_json_dict(raw: str) -> dict[str, Any] | None:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = extract_python_code(cleaned)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _match_candidate_key(pick: str, candidates: list[EditTarget]) -> str | None:
    norm = pick.strip()
    if not norm:
        return None
    for target in candidates:
        sym = target.symbol
        key = f"{sym.file}:{sym.qualname}"
        if norm == key or norm == f"{sym.file}#{sym.qualname}":
            return key
    for target in candidates:
        sym = target.symbol
        key = f"{sym.file}:{sym.qualname}"
        if norm in key or norm == sym.qualname or norm == sym.name:
            return key
    return None


def _parse_scout_selection(
    raw: str, candidates: list[EditTarget]
) -> tuple[list[str], str, list[str]]:
    data = _extract_json_dict(raw)
    if data is None:
        return [], raw.strip()[:240], []

    raw_picks = data.get("selected_targets")
    picks: list[str] = []
    if isinstance(raw_picks, list):
        for item in raw_picks:
            matched = _match_candidate_key(str(item), candidates)
            if matched and matched not in picks:
                picks.append(matched)

    summary = str(data.get("summary") or "").strip()
    raw_untested = data.get("untested_areas")
    untested = (
        [str(x).strip() for x in raw_untested if str(x).strip()]
        if isinstance(raw_untested, list)
        else []
    )
    return picks, summary, untested


async def _call_remote_ask(
    remote_api_url: str,
    *,
    prompt: str,
    mode: str,
    model: str,
    critic_model: str,
) -> VerifiedResponse:
    """Delegate verification inference to a remote Calibrated Consensus Web Studio / Kaggle URL."""
    base = remote_api_url.rstrip("/")
    payload = {
        "prompt": prompt,
        "mode": mode,
        "model": model,
        "critic_model": critic_model,
    }
    async with httpx.AsyncClient(timeout=90.0) as client:
        resp = await client.post(f"{base}/api/ask", json=payload)
        resp.raise_for_status()
        return VerifiedResponse.model_validate(resp.json())


class VerifiedRepoScout:
    """Two-tier repository scout: deterministic AST by default, 2-model cross-check on demand."""

    def __init__(
        self,
        *,
        client_factory: Callable[[str], LLMClient] | None = None,
        model: str | None = None,
        critic_model: str | None = None,
        ollama_base_url: str | None = None,
        remote_api_url: str | None = None,
        sandbox_timeout: float | None = None,
    ) -> None:
        settings = load_settings()
        self.model = model or settings.local_model
        self.critic_model = critic_model or settings.critic_model
        self.ollama_base_url = ollama_base_url or settings.ollama_base_url
        self.remote_api_url = (
            remote_api_url if remote_api_url is not None else settings.remote_api_url
        ).strip()
        self.sandbox_timeout = (
            sandbox_timeout
            if sandbox_timeout is not None
            else float(settings.sandbox_timeout_seconds)
        )
        self._client_factory = client_factory or self._default_client_factory

    def _default_client_factory(self, model_name: str) -> LLMClient:
        return OllamaClient(model=model_name, base_url=self.ollama_base_url)

    async def _expand_keywords(self, query: str) -> list[str]:
        client = self._client_factory(self.model)
        resp = await client.generate(
            [
                Message(role="system", content=_KEYWORD_EXPANDER_PROMPT),
                Message(role="user", content=query),
            ],
            temperature=0.0,
            json_mode=True,
            max_tokens=64,
        )
        data = _extract_json_dict(resp.content)
        if not data or not isinstance(data.get("keywords"), list):
            return []
        return [str(k).strip() for k in data["keywords"] if str(k).strip()][:8]

    async def locate(
        self,
        repo_path: str | Path,
        query: str,
        *,
        mode: str = "ast",
        top_k: int = 6,
        extra_keywords: list[str] | None = None,
    ) -> ScoutReport:
        """Locate candidate edit targets in deterministic `ast` or 2-model `verified` mode."""
        normalized_mode = mode.strip().lower()
        if normalized_mode == "ast":
            return scout_repository(
                repo_path,
                query,
                top_k=top_k,
                extra_keywords=extra_keywords,
            )

        keywords = list(extra_keywords or [])
        base_report: ScoutReport | None = None
        try:
            if not keywords and not self.remote_api_url:
                keywords = await self._expand_keywords(query)

            base_report = scout_repository(
                repo_path,
                query,
                top_k=max(top_k, 8),
                extra_keywords=keywords,
            )
            if not base_report.targets:
                base_report.mode = "verified"
                base_report.confidence = "unverified"
                base_report.verified_summary = (
                    "No AST or text candidates matched query; skipped LLM verification."
                )
                return base_report

            llm_ctx = build_llm_context(base_report, max_chars=7500)
            user_prompt = f"Query: {query}\n\nCandidates:\n{llm_ctx}"

            if self.remote_api_url:
                remote_resp = await _call_remote_ask(
                    self.remote_api_url,
                    prompt=f"{_SCOUT_VERIFIER_PROMPT}\n\n{user_prompt}",
                    mode="deep",
                    model=self.model,
                    critic_model=self.critic_model,
                )
                picks, summary, extra_untested = _parse_scout_selection(
                    remote_resp.answer, base_report.targets
                )
                reranked = self._rerank_targets(base_report.targets, picks, picks, top_k=top_k)
                base_report.targets = reranked
                base_report.mode = "verified"
                base_report.confidence = remote_resp.confidence.value
                base_report.verified_summary = summary or remote_resp.answer[:280]
                base_report.disagreements = list(remote_resp.disagreements)
                for note in extra_untested:
                    if note not in base_report.untested_areas:
                        base_report.untested_areas.append(note)
                return base_report

            client_a = self._client_factory(self.model)
            client_b = (
                client_a
                if self.critic_model == self.model
                else self._client_factory(self.critic_model)
            )
            msgs = [
                Message(role="system", content=_SCOUT_VERIFIER_PROMPT),
                Message(role="user", content=user_prompt),
            ]
            resp_a, resp_b = await asyncio.gather(
                client_a.generate(msgs, temperature=0.0, json_mode=True, max_tokens=384),
                client_b.generate(msgs, temperature=0.0, json_mode=True, max_tokens=384),
            )
            picks_a, sum_a, unt_a = _parse_scout_selection(resp_a.content, base_report.targets)
            picks_b, sum_b, unt_b = _parse_scout_selection(resp_b.content, base_report.targets)

            set_a = set(picks_a)
            set_b = set(picks_b)
            agreed = bool(set_a and set_a == set_b) or (not set_a and not set_b)
            disagreements: list[str] = []
            if not agreed:
                disagreements.append(
                    f"{self.model} picked {picks_a or ['none']} vs. "
                    f"{self.critic_model} picked {picks_b or ['none']} (all preserved below)."
                )

            base_report.targets = self._rerank_targets(
                base_report.targets, picks_a, picks_b, top_k=top_k
            )
            base_report.mode = "verified"
            base_report.disagreements = disagreements
            base_report.confidence = "verified" if (agreed and picks_a) else "partial"
            summary_parts = [s for s in [sum_a, sum_b] if s]
            base_report.verified_summary = " | ".join(dict.fromkeys(summary_parts))[:400] or None
            for note in unt_a + unt_b:
                if note not in base_report.untested_areas:
                    base_report.untested_areas.append(note)
            return base_report
        except (httpx.HTTPError, OSError, TimeoutError):
            fallback = base_report or scout_repository(
                repo_path,
                query,
                top_k=top_k,
                extra_keywords=keywords,
            )
            fallback.targets = fallback.targets[: max(top_k, 1)]
            fallback.mode = "ast_fallback"
            fallback.confidence = "partial"
            if _OFFLINE_FALLBACK_NOTE not in fallback.untested_areas:
                fallback.untested_areas.append(_OFFLINE_FALLBACK_NOTE)
            return fallback

    @staticmethod
    def _rerank_targets(
        candidates: list[EditTarget],
        picks_a: list[str],
        picks_b: list[str],
        *,
        top_k: int,
    ) -> list[EditTarget]:
        by_key = {f"{t.symbol.file}:{t.symbol.qualname}": t for t in candidates}
        set_b = set(picks_b)
        ordered: list[EditTarget] = []
        seen: set[str] = set()

        for key in picks_a:
            if key in set_b and key in by_key and key not in seen:
                target = by_key[key].model_copy(deep=True)
                target.match_reasons = [*target.match_reasons, "2-model consensus"]
                ordered.append(target)
                seen.add(key)

        for key, label in [(k, "Agent A pick") for k in picks_a] + [
            (k, "Agent B pick") for k in picks_b
        ]:
            if key in by_key and key not in seen:
                target = by_key[key].model_copy(deep=True)
                target.match_reasons = [*target.match_reasons, label]
                ordered.append(target)
                seen.add(key)

        for target in candidates:
            key = f"{target.symbol.file}:{target.symbol.qualname}"
            if key not in seen:
                ordered.append(target)
                seen.add(key)

        return ordered[: max(top_k, 1)]

    async def ask_project(
        self,
        repo_path: str | Path,
        question: str,
        *,
        mode: str = "fast",
        top_k: int = 5,
    ) -> VerifiedResponse:
        """Answer a repository question grounded in AST-retrieved snippets + optional debate."""
        start = time.perf_counter()
        keywords: list[str] = []
        try:
            if not self.remote_api_url:
                keywords = await self._expand_keywords(question)
        except (httpx.HTTPError, OSError, TimeoutError):
            keywords = []

        report = scout_repository(
            repo_path,
            question,
            top_k=top_k,
            extra_keywords=keywords,
        )
        llm_ctx = build_llm_context(report, max_chars=7500)
        grounded_prompt = (
            f"{question}\n\n"
            "Use ONLY the verified repository snippets below and cite exact `file:Lstart-Lend` "
            "ranges. If the snippets do not contain the answer, state clearly what is missing.\n\n"
            f"{llm_ctx}"
        )
        repo_claims = [
            Claim(
                text=f"{t.symbol.qualname} — {t.symbol.signature}",
                status=ClaimStatus.VERIFIED,
                evidence=", ".join(t.match_reasons),
                source=f"repo:{t.symbol.file}#L{t.symbol.start_line}-L{t.symbol.end_line}",
            )
            for t in report.targets
        ]

        try:
            ver_mode = VerificationMode(mode.strip().lower())
            if self.remote_api_url:
                response = await _call_remote_ask(
                    self.remote_api_url,
                    prompt=grounded_prompt,
                    mode=ver_mode.value,
                    model=self.model,
                    critic_model=self.critic_model,
                )
            else:
                gen_client = self._client_factory(self.model)
                critic_client = (
                    gen_client
                    if self.critic_model == self.model
                    else self._client_factory(self.critic_model)
                )
                consensus = MultiAgentConsensus(
                    gen_client,
                    critic_client,
                    mode=ver_mode,
                    sandbox_timeout=self.sandbox_timeout,
                )
                response = await consensus.run(grounded_prompt)

            existing_sources = {c.source for c in response.claims}
            for claim in repo_claims:
                if claim.source not in existing_sources:
                    response.claims.append(claim)
            for note in report.untested_areas:
                if note not in response.untested_areas:
                    response.untested_areas.append(note)
            if response.total_latency_ms is None:
                response.total_latency_ms = (time.perf_counter() - start) * 1000.0
            return response
        except (httpx.HTTPError, OSError, TimeoutError):
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            fallback_md = format_scout_report_markdown(report)
            return VerifiedResponse(
                answer=f"{_OFFLINE_FALLBACK_NOTE}\n\n{fallback_md}",
                confidence=ConfidenceLevel.UNVERIFIED,
                confidence_score=0.2,
                claims=repo_claims,
                untested_areas=[_OFFLINE_FALLBACK_NOTE, *report.untested_areas],
                verification_summary="Deterministic AST fallback (LLM backend unavailable).",
                total_latency_ms=elapsed_ms,
            )
