"""Asynchronous benchmark runner with concurrency control and JSON report persistence."""

import argparse
import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel

from verified_ai.agents.baseline import SingleAgentBaseline
from verified_ai.agents.consensus import MultiAgentConsensus
from verified_ai.config import load_settings
from verified_ai.eval.calibrator import LearnedCalibrator
from verified_ai.eval.dataset import EvalCase, EvalDataset, load_eval_dataset
from verified_ai.eval.scorer import CaseScore, EvalSummary, score_case, summarize_scores
from verified_ai.llm.ollama import OllamaClient
from verified_ai.schemas import VerificationMode, VerifiedResponse

DEFAULT_DATASET_PATH = Path("data/eval/python_dev_v1.json")
DEFAULT_RESULTS_DIR = Path("data/results")


class VerifiableAgent(Protocol):
    """Any baseline or multi-agent system that answers a prompt with a VerifiedResponse."""

    async def run(self, prompt: str) -> VerifiedResponse:
        """Process a single prompt and return a VerifiedResponse."""
        ...


class CaseRunRecord(BaseModel):
    """Combined per-case output and score saved in benchmark reports."""

    case_id: str
    response: VerifiedResponse
    score: CaseScore


class BenchmarkReport(BaseModel):
    """Complete serializable benchmark report."""

    run_name: str
    model: str
    dataset_version: str
    created_at: str
    summary: EvalSummary
    records: list[CaseRunRecord]


async def _evaluate_single_case(
    agent: VerifiableAgent,
    case: EvalCase,
    semaphore: asyncio.Semaphore,
    sandbox_timeout: float,
) -> CaseRunRecord:
    async with semaphore:
        response = await agent.run(case.prompt)
    score = score_case(case, response, sandbox_timeout=sandbox_timeout)
    return CaseRunRecord(case_id=case.id, response=response, score=score)


async def run_benchmark(
    agent: VerifiableAgent,
    dataset: EvalDataset,
    *,
    run_name: str,
    model: str,
    max_concurrency: int = 1,
    sandbox_timeout: float = 10.0,
    limit: int | None = None,
) -> BenchmarkReport:
    """Run an agent over an EvalDataset with bounded concurrency and return a BenchmarkReport."""
    if max_concurrency <= 0:
        raise ValueError("max_concurrency must be positive")

    cases = dataset.cases[:limit] if limit is not None else dataset.cases
    semaphore = asyncio.Semaphore(max_concurrency)

    records = await asyncio.gather(
        *(
            _evaluate_single_case(agent, case, semaphore, sandbox_timeout)
            for case in cases
        )
    )
    summary = summarize_scores([rec.score for rec in records])
    return BenchmarkReport(
        run_name=run_name,
        model=model,
        dataset_version=dataset.version,
        created_at=datetime.now(timezone.utc).isoformat(),  # noqa: UP017
        summary=summary,
        records=list(records),
    )


def save_report(report: BenchmarkReport, output_dir: Path | str = DEFAULT_RESULTS_DIR) -> Path:
    """Persist a BenchmarkReport as formatted UTF-8 JSON inside output_dir."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_model = report.model.replace(":", "_").replace("/", "_")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")  # noqa: UP017
    out_path = out_dir / f"{report.run_name}_{safe_model}_{timestamp}.json"
    out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return out_path


def format_summary_table(report: BenchmarkReport) -> str:
    """Format an EvalSummary as a readable terminal report."""
    s = report.summary
    lines = [
        f"=== Benchmark Report: {report.run_name} ({report.model}) ===",
        f"Cases evaluated      : {s.total_cases} (dataset v{report.dataset_version})",
        f"Overall accuracy     : {s.overall_accuracy * 100:.1f}%",
        f"  - Coding Pass@1    : {s.coding_pass_rate * 100:.1f}%",
        f"  - API Factuality   : {s.api_factuality_rate * 100:.1f}%",
        f"  - Trap Abstention  : {s.abstention_accuracy * 100:.1f}%",
        f"Hallucination rate   : {s.hallucination_rate * 100:.1f}%",
        f"Calibration (ECE)    : {s.ece:.4f}",
        f"Language breakdown   : VI={s.vi_accuracy * 100:.1f}% | EN={s.en_accuracy * 100:.1f}%",
        f"Latency (mean / p95) : {s.mean_latency_ms:.0f} ms / {s.p95_latency_ms:.0f} ms",
        f"Total tokens / cost  : {s.total_tokens} tokens / ${s.total_cost_usd:.4f}",
    ]
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Baseline or Multi-Agent Consensus benchmark.")
    parser.add_argument("--mode", choices=["baseline", "consensus"], default="baseline")
    parser.add_argument(
        "--verification-mode",
        choices=["fast", "standard", "deep"],
        default="standard",
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--critic-model", type=str, default=None)
    parser.add_argument("--max-concurrency", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--calibrator", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for running local Ollama baseline or consensus benchmarks."""
    args = _parse_args()
    settings = load_settings()
    model_name = args.model or settings.local_model
    cal_path = args.calibrator or (
        Path(settings.calibrator_path) if settings.calibrator_path else None
    )
    calibrator = (
        LearnedCalibrator.load(cal_path)
        if cal_path is not None and cal_path.is_file()
        else None
    )

    dataset = load_eval_dataset(args.dataset)
    generator_client = OllamaClient(model=model_name, base_url=settings.ollama_base_url)

    agent: VerifiableAgent
    if args.mode == "consensus":
        critic_name = args.critic_model or model_name
        critic_client = (
            generator_client
            if critic_name == model_name
            else OllamaClient(model=critic_name, base_url=settings.ollama_base_url)
        )
        ver_mode = VerificationMode(args.verification_mode)
        agent = MultiAgentConsensus(
            generator_client,
            critic_client,
            mode=ver_mode,
            sandbox_timeout=float(settings.sandbox_timeout_seconds),
            calibrator=calibrator,
        )
        run_name = f"consensus_{ver_mode.value}"
        report_model = model_name if critic_name == model_name else f"{model_name}+{critic_name}"
    else:
        agent = SingleAgentBaseline(generator_client)
        run_name = "baseline"
        report_model = model_name

    report = asyncio.run(
        run_benchmark(
            agent,
            dataset,
            run_name=run_name,
            model=report_model,
            max_concurrency=args.max_concurrency,
            sandbox_timeout=float(settings.sandbox_timeout_seconds),
            limit=args.limit,
        )
    )
    saved_path = save_report(report, output_dir=args.output_dir)
    print(format_summary_table(report))
    print(f"Saved detailed report to: {saved_path}")


if __name__ == "__main__":
    main()
