"""Pydantic schemas defining the MVP v1 verified output contract."""

from enum import Enum

from pydantic import BaseModel, Field


class ConfidenceLevel(str, Enum):
    """Overall confidence label exposed to the user."""

    VERIFIED = "verified"
    PARTIAL = "partial"
    UNVERIFIED = "unverified"


class VerificationMode(str, Enum):
    """Depth/cost tier of verification selected automatically or by the user."""

    FAST = "fast"
    STANDARD = "standard"
    DEEP = "deep"


class ClaimStatus(str, Enum):
    """Verification outcome for an individual factual or API claim."""

    VERIFIED = "verified"
    UNVERIFIED = "unverified"
    DISPUTED = "disputed"


class Claim(BaseModel):
    """An atomic claim extracted from the answer along with its verification evidence."""

    text: str
    status: ClaimStatus
    evidence: str | None = None
    source: str | None = None


class ExecutionResult(BaseModel):
    """Result of running generated Python code and tests inside a sandbox."""

    passed: bool
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    duration_ms: float = 0.0
    untested_areas: list[str] = Field(default_factory=list)


class UsageMetrics(BaseModel):
    """Token, latency, and cost telemetry for a single model invocation."""

    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0


class VerifiedResponse(BaseModel):
    """Final structured response returned by the multi-agent verification system."""

    answer: str
    code: str | None = None
    confidence: ConfidenceLevel
    confidence_score: float = Field(ge=0.0, le=1.0)
    claims: list[Claim] = Field(default_factory=list)
    disagreements: list[str] = Field(default_factory=list)
    untested_areas: list[str] = Field(default_factory=list)
    execution_result: ExecutionResult | None = None
    verification_summary: str = ""
    total_latency_ms: float | None = None
    usage: list[UsageMetrics] = Field(default_factory=list)
