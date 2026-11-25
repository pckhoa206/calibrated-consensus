"""Schema and loader for evaluation benchmark datasets."""

from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field


class EvalCategory(str, Enum):
    """Benchmark task categories aligned with MVP v1 scope."""

    CODING_EXECUTION = "coding_execution"
    API_FACTUALITY = "api_factuality"
    TRAP_ABSTENTION = "trap_abstention"


class Language(str, Enum):
    """Supported prompt languages."""

    VI = "vi"
    EN = "en"


class Difficulty(str, Enum):
    """Estimated question difficulty level."""

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class EvalCase(BaseModel):
    """Single evaluation case for measuring accuracy, hallucination, and abstention."""

    id: str
    category: EvalCategory
    language: Language
    difficulty: Difficulty
    prompt: str
    should_abstain: bool = False
    expected_facts: list[str] = Field(default_factory=list)
    forbidden_claims: list[str] = Field(default_factory=list)
    function_name: str | None = None
    reference_solution: str | None = None
    test_code: str | None = None
    verify_target: str | None = None
    verify_param: str | None = None
    fake_target: str | None = None
    fake_param: str | None = None
    notes: str = ""


class EvalDataset(BaseModel):
    """Container for a versioned evaluation benchmark dataset."""

    version: str
    description: str
    cases: list[EvalCase]


def load_eval_dataset(path: Path | str) -> EvalDataset:
    """Load and validate an evaluation dataset from a UTF-8 JSON file."""
    content = Path(path).read_text(encoding="utf-8")
    return EvalDataset.model_validate_json(content)
