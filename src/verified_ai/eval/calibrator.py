"""Pure-Python L2-regularized Logistic Calibration (Platt Scaling) with k-fold CV."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from pydantic import BaseModel, Field

from verified_ai.eval.scorer import compute_ece
from verified_ai.schemas import ConfidenceLevel, VerifiedResponse

FEATURE_NAMES: list[str] = [
    "has_code",
    "sandbox_passed",
    "sandbox_failed",
    "has_api_claim",
    "has_missing_api_claim",
    "agents_agree",
    "abstained_signal",
    "raw_confidence",
]


def _sigmoid(z: float) -> float:
    if z >= 35.0:
        return 1.0 - 1e-15
    if z <= -35.0:
        return 1e-15
    return 1.0 / (1.0 + math.exp(-z))


def extract_calibration_features(response: VerifiedResponse) -> list[float]:
    """Extract deterministic runtime and agreement features from a VerifiedResponse."""
    has_code = (
        1.0
        if (response.code and response.code.strip()) or response.execution_result is not None
        else 0.0
    )
    sandbox_passed = (
        1.0
        if (response.execution_result is not None and response.execution_result.passed)
        else 0.0
    )
    sandbox_failed = (
        1.0
        if (response.execution_result is not None and not response.execution_result.passed)
        else 0.0
    )
    has_api_claim = (
        1.0
        if any(c.source and c.source.startswith("python:inspect:") for c in response.claims)
        else 0.0
    )
    has_missing_api_claim = (
        1.0 if any("DOES NOT EXIST" in c.text for c in response.claims) else 0.0
    )
    agents_agree = 1.0 if not response.disagreements else 0.0
    abstained_signal = 1.0 if response.confidence == ConfidenceLevel.UNVERIFIED else 0.0
    raw_confidence = min(max(float(response.confidence_score), 0.0), 1.0)

    return [
        has_code,
        sandbox_passed,
        sandbox_failed,
        has_api_claim,
        has_missing_api_claim,
        agents_agree,
        abstained_signal,
        raw_confidence,
    ]


def compute_brier_score(confidences: list[float], outcomes: list[bool]) -> float:
    """Compute mean squared error between predicted probabilities and binary outcomes."""
    if not confidences or len(confidences) != len(outcomes):
        return 0.0
    total = 0.0
    for conf, ok in zip(confidences, outcomes, strict=True):
        clamped = min(max(float(conf), 0.0), 1.0)
        target = 1.0 if ok else 0.0
        diff = clamped - target
        total += diff * diff
    return total / len(confidences)


def fit_logistic_calibrator(
    features: list[list[float]],
    outcomes: list[bool],
    *,
    l2_lambda: float = 1.0,
    max_iter: int = 800,
    lr: float = 0.25,
) -> tuple[list[float], float]:
    """Fit L2-regularized logistic regression weights via batch gradient descent."""
    if not features or len(features) != len(outcomes):
        raise ValueError("features and outcomes must be non-empty and match in length")

    n_samples = len(features)
    n_features = len(features[0])
    weights = [0.0] * n_features
    bias = 0.0
    targets = [1.0 if ok else 0.0 for ok in outcomes]

    for _ in range(max_iter):
        grad_w = [0.0] * n_features
        grad_b = 0.0
        for row, y in zip(features, targets, strict=True):
            z = bias + sum(w * x for w, x in zip(weights, row, strict=True))
            err = _sigmoid(z) - y
            grad_b += err
            for j in range(n_features):
                grad_w[j] += err * row[j]

        bias -= lr * (grad_b / n_samples)
        for j in range(n_features):
            reg = (l2_lambda / n_samples) * weights[j]
            weights[j] -= lr * ((grad_w[j] / n_samples) + reg)

    return weights, bias


class LearnedCalibrator(BaseModel):
    """Serializable multi-feature logistic confidence calibrator."""

    feature_names: list[str] = Field(default_factory=lambda: list(FEATURE_NAMES))
    weights: list[float]
    bias: float
    l2_lambda: float = 1.0
    train_cases: int
    rule_ece: float
    cv_ece: float
    rule_brier: float
    cv_brier: float
    trained_on: str = ""

    def predict_from_features(self, row: list[float]) -> float:
        """Predict calibrated probability from an already-extracted feature vector."""
        z = self.bias + sum(w * x for w, x in zip(self.weights, row, strict=True))
        return round(_sigmoid(z), 6)

    def predict_proba(self, response: VerifiedResponse) -> float:
        """Predict calibrated probability directly from a VerifiedResponse."""
        return self.predict_from_features(extract_calibration_features(response))

    def save(self, path: Path | str) -> Path:
        """Persist calibrated weights and CV metrics to UTF-8 JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | str) -> LearnedCalibrator:
        """Load a previously fitted LearnedCalibrator from JSON."""
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


def _stratified_kfold_indices(outcomes: list[bool], n_folds: int) -> list[list[int]]:
    pos = [idx for idx, ok in enumerate(outcomes) if ok]
    neg = [idx for idx, ok in enumerate(outcomes) if not ok]
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for pos_i, idx in enumerate(pos):
        folds[pos_i % n_folds].append(idx)
    for neg_i, idx in enumerate(neg):
        folds[neg_i % n_folds].append(idx)
    return [sorted(fold) for fold in folds if fold]


def train_and_cross_validate(
    report: object,
    *,
    n_folds: int = 5,
    l2_lambda: float = 1.0,
    num_bins: int = 5,
) -> tuple[LearnedCalibrator, list[float]]:
    """Train a LearnedCalibrator with deterministic stratified k-fold CV on a BenchmarkReport."""
    records = getattr(report, "records", None)
    if not records:
        raise ValueError("BenchmarkReport contains no records")

    features = [extract_calibration_features(rec.response) for rec in records]
    outcomes = [bool(rec.score.passed) for rec in records]
    rule_confs = [float(rec.score.confidence_score) for rec in records]

    effective_folds = max(2, min(n_folds, len(records)))
    folds = _stratified_kfold_indices(outcomes, effective_folds)
    oof_preds = [0.5] * len(records)

    for val_indices in folds:
        val_set = set(val_indices)
        train_x = [features[i] for i in range(len(records)) if i not in val_set]
        train_y = [outcomes[i] for i in range(len(records)) if i not in val_set]
        if not train_x:
            continue
        w_fold, b_fold = fit_logistic_calibrator(train_x, train_y, l2_lambda=l2_lambda)
        for i in val_indices:
            z = b_fold + sum(w * x for w, x in zip(w_fold, features[i], strict=True))
            oof_preds[i] = _sigmoid(z)

    final_weights, final_bias = fit_logistic_calibrator(
        features, outcomes, l2_lambda=l2_lambda
    )
    run_name = str(getattr(report, "run_name", ""))
    model_name = str(getattr(report, "model", ""))
    dataset_ver = str(getattr(report, "dataset_version", ""))

    calibrator = LearnedCalibrator(
        weights=[round(w, 6) for w in final_weights],
        bias=round(final_bias, 6),
        l2_lambda=l2_lambda,
        train_cases=len(records),
        rule_ece=round(compute_ece(rule_confs, outcomes, num_bins=num_bins), 6),
        cv_ece=round(compute_ece(oof_preds, outcomes, num_bins=num_bins), 6),
        rule_brier=round(compute_brier_score(rule_confs, outcomes), 6),
        cv_brier=round(compute_brier_score(oof_preds, outcomes), 6),
        trained_on=f"{run_name} ({model_name}) on dataset v{dataset_ver}",
    )
    return calibrator, oof_preds


def evaluate_calibrator_on_report(
    calibrator: LearnedCalibrator,
    report: object,
    *,
    num_bins: int = 5,
) -> dict[str, float]:
    """Compare rule-based vs. learned calibration ECE & Brier on any BenchmarkReport."""
    records = getattr(report, "records", [])
    if not records:
        raise ValueError("BenchmarkReport contains no records")

    outcomes = [bool(rec.score.passed) for rec in records]
    rule_confs = [float(rec.score.confidence_score) for rec in records]
    learned_confs = [calibrator.predict_proba(rec.response) for rec in records]

    return {
        "rule_ece": round(compute_ece(rule_confs, outcomes, num_bins=num_bins), 6),
        "learned_ece": round(compute_ece(learned_confs, outcomes, num_bins=num_bins), 6),
        "rule_brier": round(compute_brier_score(rule_confs, outcomes), 6),
        "learned_brier": round(compute_brier_score(learned_confs, outcomes), 6),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit and cross-validate a logistic confidence calibrator from a benchmark report."
    )
    parser.add_argument("--report", type=Path, required=True, help="Calibration BenchmarkReport JSON")
    parser.add_argument("--output", type=Path, required=True, help="Output calibrator JSON path")
    parser.add_argument("--eval-report", type=Path, default=None, help="Optional held-out report JSON")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--l2", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for fitting and evaluating LearnedCalibrator."""
    from verified_ai.eval.runner import BenchmarkReport

    args = _parse_args()
    cal_report = BenchmarkReport.model_validate_json(args.report.read_text(encoding="utf-8"))
    calibrator, _ = train_and_cross_validate(
        cal_report,
        n_folds=args.folds,
        l2_lambda=args.l2,
    )
    saved = calibrator.save(args.output)

    print("=== Learned Logistic Calibrator Summary ===")
    print(f"Trained on       : {calibrator.trained_on} ({calibrator.train_cases} cases)")
    print(f"CV Folds / L2    : {args.folds}-fold / l2={calibrator.l2_lambda}")
    print(f"Rule ECE -> CV   : {calibrator.rule_ece:.4f} -> {calibrator.cv_ece:.4f}")
    print(f"Rule Brier -> CV : {calibrator.rule_brier:.4f} -> {calibrator.cv_brier:.4f}")
    print(f"Bias             : {calibrator.bias:+.4f}")
    for name, weight in zip(calibrator.feature_names, calibrator.weights, strict=True):
        print(f"  {name:<22}: {weight:+.4f}")

    if args.eval_report is not None:
        heldout = BenchmarkReport.model_validate_json(args.eval_report.read_text(encoding="utf-8"))
        metrics = evaluate_calibrator_on_report(calibrator, heldout)
        print("=== Held-Out Evaluation ===")
        print(
            f"Rule ECE -> Learned   : {metrics['rule_ece']:.4f} -> {metrics['learned_ece']:.4f}"
        )
        print(
            f"Rule Brier -> Learned : {metrics['rule_brier']:.4f} -> {metrics['learned_brier']:.4f}"
        )
    print(f"Saved calibrator to: {saved}")


if __name__ == "__main__":
    main()
