"""Evaluation runners and metrics computation."""

from verified_ai.eval.dataset import (
    Difficulty,
    EvalCase,
    EvalCategory,
    EvalDataset,
    Language,
    load_eval_dataset,
)
from verified_ai.eval.runner import (
    BenchmarkReport,
    CaseRunRecord,
    VerifiableAgent,
    format_summary_table,
    run_benchmark,
    save_report,
)
from verified_ai.eval.scorer import (
    CaseScore,
    EvalSummary,
    code_uses_fake_api,
    compute_ece,
    score_case,
    summarize_scores,
)

__all__ = [
    "BenchmarkReport",
    "CaseRunRecord",
    "CaseScore",
    "Difficulty",
    "EvalCase",
    "EvalCategory",
    "EvalDataset",
    "EvalSummary",
    "Language",
    "VerifiableAgent",
    "code_uses_fake_api",
    "compute_ece",
    "format_summary_table",
    "load_eval_dataset",
    "run_benchmark",
    "save_report",
    "score_case",
    "summarize_scores",
]
